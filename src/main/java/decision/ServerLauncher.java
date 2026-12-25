package decision;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Consumer;

/** Starts a llama-server process and waits until it is healthy. */
public interface ServerLauncher {

  /**
   * A running server: its process, the port it listens on, its log file and the pids file that
   * records it (null if none).
   */
  record Launched(Process process, int port, Path log, Path pidsFile) {
    /** A server that is not recorded in any pids file. */
    public Launched(Process process, int port, Path log) {
      this(process, port, log, null);
    }
  }

  /**
   * Launches {@code binary} with the standard arguments plus {@code modelArgs}.
   *
   * @param logDir directory for the server log file
   * @param progress receives a line of text now and then while the server starts
   */
  Launched launch(Path binary, List<String> modelArgs, Path logDir, Consumer<String> progress)
      throws IOException;

  /** Like {@link #launch(Path, List, Path, Consumer)} without progress reports. */
  default Launched launch(Path binary, List<String> modelArgs, Path logDir) throws IOException {
    return launch(binary, modelArgs, logDir, line -> {});
  }
}
