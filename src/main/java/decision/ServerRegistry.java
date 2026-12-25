package decision;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Predicate;
import java.util.function.Supplier;

/**
 * JVM-wide registry of running llama-servers, shared by all workspaces.
 *
 * <p>NetLogo gives each workspace its own extension class loader, so static fields are not shared.
 * The registry therefore lives in {@link System#getProperties()} and holds JDK types only. Each
 * value is {@code {Process, Integer port, Path log, Set<String> users, Path pidsFile}}.
 */
public final class ServerRegistry {
  static final String KEY = "decision.extension.registry.v2";

  /**
   * Production orphan predicate: the process is a llama-server executable. The real guard against a
   * reused PID is the recorded start instant, checked by {@link #cleanOrphans}.
   */
  public static final Predicate<ProcessHandle> IS_LLAMA_SERVER =
      h -> {
        String cmd = h.info().command().orElse("");
        return cmd.endsWith("llama-server") || cmd.endsWith("llama-server.exe");
      };

  private static final long STOP_WAIT_SECONDS = 5;

  private ServerRegistry() {}

  @SuppressWarnings("unchecked")
  private static Map<String, Object[]> map() {
    return (Map<String, Object[]>)
        System.getProperties().computeIfAbsent(KEY, k -> new ConcurrentHashMap<String, Object[]>());
  }

  /** The keys ({@link ModelArgs#registryKey}) of the servers that are running now. */
  static List<String> runningKeys() {
    List<String> keys = new ArrayList<>();
    map()
        .forEach((key, entry) -> {
          if (((Process) entry[0]).isAlive()) {
            keys.add(key);
          }
        });
    return keys;
  }

  /** The shared monitor guarding the registry and the pids file. */
  static Object lock() {
    return map();
  }

  /**
   * Returns the live server for {@code key}, launching one with {@code launch} if there is none,
   * and records {@code workspaceId} as a user. The monitor is held while launching, so a slow
   * launch blocks other acquires. If {@code launch} throws, nothing is registered.
   */
  @SuppressWarnings("unchecked")
  public static ServerLauncher.Launched acquire(
      String workspaceId, String key, Supplier<ServerLauncher.Launched> launch) {
    Map<String, Object[]> m = map();
    synchronized (m) {
      Object[] e = m.get(key);
      if (e != null && !((Process) e[0]).isAlive()) {
        m.remove(key);
        e = null;
      }
      if (e == null) {
        ServerLauncher.Launched l = launch.get();
        Set<String> users = new HashSet<>();
        e = new Object[] {l.process(), Integer.valueOf(l.port()), l.log(), users, l.pidsFile()};
        m.put(key, e);
      }
      ((Set<String>) e[3]).add(workspaceId);
      return new ServerLauncher.Launched((Process) e[0], (Integer) e[1], (Path) e[2], (Path) e[4]);
    }
  }

  /**
   * Removes the user; when no users remain, stops the server, removes its line from the pids file
   * and deletes its log. Idempotent.
   */
  @SuppressWarnings("unchecked")
  public static void release(String workspaceId, String key) {
    Map<String, Object[]> m = map();
    synchronized (m) {
      Object[] e = m.get(key);
      if (e == null) {
        return;
      }
      Set<String> users = (Set<String>) e[3];
      users.remove(workspaceId);
      if (users.isEmpty()) {
        m.remove(key);
        Process p = (Process) e[0];
        stop(p);
        forget(p.pid(), (Path) e[4], (Path) e[2]);
      }
    }
  }

  /** Best effort: drops the server's pids line and log file; failures are ignored. */
  private static void forget(long serverPid, Path pidsFile, Path log) {
    if (pidsFile != null) {
      try {
        removeLine(pidsFile, serverPid);
      } catch (IOException | UncheckedIOException ex) {
        // a stale line is harmless: cleanOrphans checks the start instant
      }
    }
    if (log != null) {
      try {
        Files.deleteIfExists(log);
      } catch (IOException ex) {
        // leaving a log behind is harmless
      }
    }
  }

  private static void removeLine(Path pidsFile, long serverPid) throws IOException {
    synchronized (lock()) {
      if (!Files.exists(pidsFile)) {
        return;
      }
      List<String> keep = new ArrayList<>();
      for (String line : Files.readAllLines(pidsFile, StandardCharsets.UTF_8)) {
        String[] parts = line.trim().split("\\s+");
        if (parts[0].equals(Long.toString(serverPid))) {
          continue;
        }
        keep.add(line);
      }
      writeAtomically(pidsFile, keep);
    }
  }

  private static void writeAtomically(Path pidsFile, List<String> lines) throws IOException {
    Path tmp = pidsFile.resolveSibling(pidsFile.getFileName() + ".tmp");
    Files.write(tmp, lines, StandardCharsets.UTF_8);
    Files.move(tmp, pidsFile, StandardCopyOption.REPLACE_EXISTING);
  }

  /** Port of the live server for {@code key}, or -1. */
  public static int portOf(String key) {
    Map<String, Object[]> m = map();
    synchronized (m) {
      Object[] e = m.get(key);
      if (e == null || !((Process) e[0]).isAlive()) {
        return -1;
      }
      return (Integer) e[1];
    }
  }

  /**
   * Stops recorded servers whose owner JVM is gone and that match {@code isServer}, then rewrites
   * {@code pidsFile} keeping only entries whose server and owner are both alive. A server is
   * stopped only if its PID is not also recorded with a live owner and the live process started at
   * the instant recorded in its line (lines without one are never killed, only dropped).
   */
  public static void cleanOrphans(Path pidsFile, Predicate<ProcessHandle> isServer)
      throws IOException {
    String prefix = "decision: cannot clean orphaned servers using " + pidsFile + ": ";
    try {
      cleanOrphansUnwrapped(pidsFile, isServer);
    } catch (IOException e) {
      throw prefixed(e, prefix);
    } catch (UncheckedIOException e) {
      throw prefixed(e.getCause(), prefix);
    }
  }

  private static IOException prefixed(IOException e, String prefix) {
    if (e.getMessage() != null && e.getMessage().startsWith("decision: ")) {
      return e;
    }
    return new IOException(prefix + e.getMessage(), e);
  }

  /** One parsed line of the pids file; {@code startMillis} is -1 when not recorded. */
  private record Entry(long serverPid, long ownerPid, long startMillis, String text) {}

  private static Entry parse(String line) {
    String[] parts = line.trim().split("\\s+");
    if (parts.length != 2 && parts.length != 3) {
      return null;
    }
    try {
      long start = -1;
      if (parts.length == 3 && !parts[2].equals("-")) {
        start = Long.parseLong(parts[2]);
      }
      return new Entry(Long.parseLong(parts[0]), Long.parseLong(parts[1]), start, line.trim());
    } catch (NumberFormatException ex) {
      return null;
    }
  }

  private static boolean isAlive(long pid) {
    return ProcessHandle.of(pid).map(ProcessHandle::isAlive).orElse(false);
  }

  private static void cleanOrphansUnwrapped(Path pidsFile, Predicate<ProcessHandle> isServer)
      throws IOException {
    synchronized (lock()) {
      if (!Files.exists(pidsFile)) {
        return;
      }
      List<Entry> entries = new ArrayList<>();
      Set<Long> ownedPids = new HashSet<>(); // servers recorded with a live owner
      for (String line : Files.readAllLines(pidsFile, StandardCharsets.UTF_8)) {
        Entry e = parse(line);
        if (e != null && isAlive(e.serverPid())) {
          entries.add(e);
          if (isAlive(e.ownerPid())) {
            ownedPids.add(e.serverPid());
          }
        }
      }
      List<String> keep = new ArrayList<>();
      for (Entry e : entries) {
        if (isAlive(e.ownerPid())) {
          keep.add(e.text());
          continue;
        }
        // Owner gone. Kill only if the PID was not reused by something else: it must not be
        // another live owner's server, and it must have the very start instant we recorded.
        if (ownedPids.contains(e.serverPid()) || e.startMillis() < 0) {
          continue;
        }
        Optional<ProcessHandle> server = ProcessHandle.of(e.serverPid());
        if (server.isPresent()
            && sameStart(server.get(), e.startMillis())
            && isServer.test(server.get())) {
          stop(server.get());
        }
      }
      writeAtomically(pidsFile, keep);
    }
  }

  private static boolean sameStart(ProcessHandle h, long startMillis) {
    return h.info().startInstant().map(i -> i.toEpochMilli() == startMillis).orElse(false);
  }

  private static void stop(Process p) {
    p.destroy();
    try {
      if (!p.waitFor(STOP_WAIT_SECONDS, TimeUnit.SECONDS)) {
        p.destroyForcibly();
      }
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      p.destroyForcibly();
    }
  }

  private static void stop(ProcessHandle h) {
    h.destroy();
    try {
      h.onExit().get(STOP_WAIT_SECONDS, TimeUnit.SECONDS);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      h.destroyForcibly();
    } catch (ExecutionException | TimeoutException e) {
      h.destroyForcibly();
    }
  }
}
