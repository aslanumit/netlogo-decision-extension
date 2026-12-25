package decision;

import java.io.IOException;
import java.nio.file.Path;
import org.nlogo.api.DefaultClassManager;
import org.nlogo.api.ExtensionManager;
import org.nlogo.api.PrimitiveManager;

/** Class manager for the {@code decision} extension. */
public class DecisionExtension extends DefaultClassManager {
  /** System property that overrides the cache root (used by the tests). */
  static final String CACHE_DIR_PROPERTY = "decision.cache.dir";

  private final WorkspaceState state = new WorkspaceState();

  /**
   * Per-user cache for llama.cpp installs, server logs and the pids file: {@code
   * decision.cache.dir} if set, else {@code <user.home>/.netlogo-decision}.
   */
  public static Path cacheRoot() {
    String dir = System.getProperty(CACHE_DIR_PROPERTY);
    Path root =
        dir != null && !dir.isEmpty()
            ? Path.of(dir)
            : Path.of(System.getProperty("user.home"), ".netlogo-decision");
    return root.toAbsolutePath();
  }

  @Override
  public void runOnce(ExtensionManager manager) {
    try {
      ServerRegistry.cleanOrphans(
          cacheRoot().resolve("servers.pids"), ServerRegistry.IS_LLAMA_SERVER);
    } catch (IOException | RuntimeException e) {
      // not fatal: at worst a server orphaned by a crash keeps running
      System.err.println(
          Primitives.extensionError("cannot clean orphaned servers: ", e).getMessage());
    }
    ModelsMenu.install(manager, state.workspaceId);
  }

  @Override
  public void load(PrimitiveManager manager) {
    manager.addPrimitive("context", new Primitives.SetContext(state));
    manager.addPrimitive("describe-state", new Primitives.DescribeState(state));
    manager.addPrimitive("include-properties", new Primitives.IncludeProperties(state));
    manager.addPrimitive("prompt", new Primitives.PromptReporter(state));
    manager.addPrimitive("set-server-path", new Primitives.SetServerPath(state));
    manager.addPrimitive("select-model", new Primitives.SelectModel(state));
    manager.addPrimitive("probabilities", new Primitives.Probabilities(state));
    manager.addPrimitive("pick", new Primitives.Pick(state));
    manager.addPrimitive("set-projector", new Primitives.SetProjector(state));
    manager.addPrimitive("set-snapshot-scale", new Primitives.SetSnapshotScale(state));
    manager.addPrimitive("set-snapshot-orientation", new Primitives.SetSnapshotOrientation(state));
    manager.addPrimitive("capture-view", new Primitives.CaptureView(state));
    manager.addPrimitive("look", new Primitives.Look(state));
    manager.addPrimitive("forget-look", new Primitives.ForgetLook(state));
    manager.addPrimitive("export-look", new Primitives.ExportLook(state));
  }

  @Override
  public void unload(ExtensionManager manager) {
    try {
      state.releaseModel();
    } finally {
      ModelsMenu.uninstall(state.workspaceId);
    }
  }

  @Override
  public void clearAll() {
    state.clearTurtlesAndContext();
  }
}
