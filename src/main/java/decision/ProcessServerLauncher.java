package decision;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.io.UncheckedIOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.nio.ByteBuffer;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;

/** Launches a real llama-server child process. */
public final class ProcessServerLauncher implements ServerLauncher {
  private static final long POLL_MILLIS = 250;
  private static final long TIMEOUT_NANOS = 30L * 60 * 1_000_000_000L;
  private static final int LOG_TAIL_LINES = 20;
  private static final int TAIL_BYTES = 16 * 1024;

  private final Path pidsFile;
  private final long progressNanos;

  /**
   * Creates a launcher.
   *
   * @param pidsFile file to which {@code "<serverPid> <ownerPid> <serverStartMillis|->"} lines are
   *     appended
   */
  public ProcessServerLauncher(Path pidsFile) {
    this(pidsFile, Duration.ofSeconds(15));
  }

  /**
   * Creates a launcher.
   *
   * @param progressInterval how often to report that the server is still starting
   */
  public ProcessServerLauncher(Path pidsFile, Duration progressInterval) {
    this.pidsFile = pidsFile;
    this.progressNanos = progressInterval.toNanos();
  }

  @Override
  public Launched launch(
      Path binary, List<String> modelArgs, Path logDir, Consumer<String> progress)
      throws IOException {
    try {
      return doLaunch(binary, modelArgs, logDir, progress);
    } catch (IOException e) {
      throw prefixed(e, "decision: cannot start llama-server " + binary + ": ");
    } catch (UncheckedIOException e) {
      throw prefixed(e.getCause(), "decision: cannot start llama-server " + binary + ": ");
    }
  }

  private static IOException prefixed(IOException e, String prefix) {
    if (e.getMessage() != null && e.getMessage().startsWith("decision: ")) {
      return e;
    }
    return new IOException(prefix + e.getMessage(), e);
  }

  private Launched doLaunch(
      Path binary, List<String> modelArgs, Path logDir, Consumer<String> progress)
      throws IOException {
    int port = freePort();
    Files.createDirectories(logDir);
    Path log = logDir.resolve("llama-server-" + port + ".log");

    List<String> cmd = new ArrayList<>();
    cmd.add(binary.toString());
    cmd.addAll(
        List.of("--host", "127.0.0.1", "--port", Integer.toString(port), "-np", "1", "-c", "4096"));
    cmd.add("--no-webui");
    // no second cache of old prompts: it replaces the state that LlamaClient saves after the
    // context
    cmd.addAll(List.of("-cram", "0"));
    cmd.addAll(List.of("-lv", "2")); // warnings and errors only: no per-request lines in the log
    cmd.addAll(modelArgs);

    Process process =
        new ProcessBuilder(cmd)
            .redirectErrorStream(true)
            .redirectOutput(ProcessBuilder.Redirect.to(log.toFile()))
            .start();
    try {
      record(process);
      Runtime.getRuntime().addShutdownHook(new Thread(process::destroy));
      awaitHealthy(process, port, log, progress);
    } catch (IOException | RuntimeException e) {
      process.destroyForcibly();
      throw e;
    }
    return new Launched(process, port, log, pidsFile);
  }

  private static int freePort() throws IOException {
    try (ServerSocket s = new ServerSocket(0, 0, InetAddress.getLoopbackAddress())) {
      return s.getLocalPort();
    }
  }

  private void record(Process process) throws IOException {
    Path parent = pidsFile.toAbsolutePath().getParent();
    if (parent != null) {
      Files.createDirectories(parent);
    }
    String start =
        process
            .toHandle()
            .info()
            .startInstant()
            .map(i -> Long.toString(i.toEpochMilli()))
            .orElse("-");
    String line = process.pid() + " " + ProcessHandle.current().pid() + " " + start + "\n";
    synchronized (ServerRegistry.lock()) {
      Files.writeString(
          pidsFile,
          line,
          StandardCharsets.UTF_8,
          StandardOpenOption.CREATE,
          StandardOpenOption.APPEND);
    }
  }

  private void awaitHealthy(Process process, int port, Path log, Consumer<String> progress)
      throws IOException {
    LlamaClient client = new LlamaClient(port);
    long begin = System.nanoTime();
    long deadline = begin + TIMEOUT_NANOS;
    long nextReport = begin + progressNanos;
    while (true) {
      if (!process.isAlive()) {
        throw new IOException(
            "decision: llama-server stopped unexpectedly. Last log lines:\n" + tail(log));
      }
      if (client.healthy()) {
        return;
      }
      if (System.nanoTime() - deadline > 0) {
        throw new IOException(
            "decision: llama-server did not become healthy within 30 minutes. Last log lines:\n"
                + tail(log));
      }
      if (System.nanoTime() - nextReport >= 0) {
        long seconds = (System.nanoTime() - begin) / 1_000_000_000L;
        progress.accept("decision: still starting llama-server (" + seconds + " s)...");
        nextReport += progressNanos;
      }
      try {
        Thread.sleep(POLL_MILLIS);
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new IOException("decision: interrupted while waiting for llama-server", e);
      }
    }
  }

  /**
   * The last lines of a server log, for error messages. Reads only the final {@link #TAIL_BYTES}
   * bytes and decodes them leniently, so a huge log or a malformed byte cannot break the report.
   */
  public static String tail(Path log) {
    try (RandomAccessFile file = new RandomAccessFile(log.toFile(), "r")) {
      long length = file.length();
      long start = Math.max(0, length - TAIL_BYTES);
      byte[] bytes = new byte[(int) (length - start)];
      file.seek(start);
      file.readFully(bytes);
      String text =
          StandardCharsets.UTF_8
              .newDecoder()
              .onMalformedInput(CodingErrorAction.REPLACE)
              .onUnmappableCharacter(CodingErrorAction.REPLACE)
              .decode(ByteBuffer.wrap(bytes))
              .toString();
      List<String> lines = new ArrayList<>(List.of(text.split("\\R", -1)));
      if (start > 0 && !lines.isEmpty()) {
        lines.remove(0); // starts mid-line
      }
      if (!lines.isEmpty() && lines.get(lines.size() - 1).isEmpty()) {
        lines.remove(lines.size() - 1); // trailing newline
      }
      int from = Math.max(0, lines.size() - LOG_TAIL_LINES);
      return String.join("\n", lines.subList(from, lines.size()));
    } catch (IOException | UncheckedIOException e) {
      return "(log unreadable: " + e.getMessage() + ")";
    }
  }
}
