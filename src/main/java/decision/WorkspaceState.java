package decision;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Base64;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.WeakHashMap;
import java.util.concurrent.TimeUnit;
import org.nlogo.api.ExtensionException;
import org.nlogo.api.Turtle;

/** Per-workspace state of one {@link DecisionExtension} instance. Instance fields only. */
public final class WorkspaceState {
  static final String NO_MODEL = "decision: no model selected. Call decision:select-model first.";
  static final String NO_PICTURES =
      "decision: the selected model cannot take pictures. Select a model with a projector"
          + " (decision:set-projector for a .gguf file).";

  /** How long a failed request waits for the server process to be seen as exited. */
  private static final long EXIT_WAIT_MILLIS = 500;

  /** Per-turtle state text, properties to include in its prompt, and snapshot. */
  public static final class TurtleEntry {
    public String state = "";
    public List<String> properties = List.of();

    /** The turtle's snapshot as PNG bytes ({@code decision:look}), or null. */
    public byte[] snapshot;

    /** Width and height of {@link #snapshot} in pixels. */
    public int snapshotSide;
  }

  /** Default pixels per patch of the captured view. */
  public static final int DEFAULT_SNAPSHOT_SCALE = 32;

  public final String workspaceId = UUID.randomUUID().toString();
  public String context = "";
  public final WeakHashMap<Turtle, TurtleEntry> turtles = new WeakHashMap<>();
  public String serverPathOverride;

  /** Pixels per patch of the captured view ({@code decision:set-snapshot-scale}). */
  public int snapshotScale = DEFAULT_SNAPSHOT_SCALE;

  /**
   * Whether snapshots keep the view's orientation instead of turning the turtle's heading up
   * ({@code decision:set-snapshot-orientation}).
   */
  public boolean snapshotNorthUp;

  /** The whole view at {@link #capturedScale} pixels per patch, or null. */
  public BufferedImage capturedView;

  /** The scale {@link #capturedView} was rendered at. */
  public int capturedScale;

  /** The projector file for the next select-model with a .gguf path, or null. */
  public Path projector;

  /** Whether the selected model takes pictures and its media marker; null until first asked. */
  public LlamaClient.MediaInfo mediaInfo;

  /** Registry key of the selected model, or null when no model is selected. */
  public String modelKey;

  /** The server registered under {@link #modelKey}, or null. */
  public ServerLauncher.Launched launched;

  /** Client for {@link #launched}, or null. */
  public LlamaClient client;

  /** Token id of {@code " " + label} for the selected model, per label. */
  public final Map<String, Integer> labelTokens = new HashMap<>();

  /**
   * The decision head of the selected model when it is a native decision model (served by
   * /v1/systemone), or null for a model whose labels are read from next-token probabilities.
   */
  public DecisionInfo decisionInfo;

  /** Token count of a text for the selected model, per text (Laya length check). */
  public final Map<String, Integer> tokenCounts = new HashMap<>();

  /** Returns the entry for the turtle, creating it if missing. */
  public synchronized TurtleEntry entry(Turtle turtle) {
    return turtles.computeIfAbsent(turtle, t -> new TurtleEntry());
  }

  /** Empties the per-turtle map (with the snapshots), the context and the captured view. */
  public synchronized void clearTurtlesAndContext() {
    turtles.clear();
    context = "";
    capturedView = null;
  }

  /** True if this workspace holds {@code key} and its server process is alive. */
  public synchronized boolean holdsLive(String key) {
    return key.equals(modelKey) && launched != null && launched.process().isAlive();
  }

  /** Makes {@code server}, registered under {@code key} for this workspace, the selected model. */
  public synchronized void useModel(String key, ServerLauncher.Launched server) {
    modelKey = key;
    launched = server;
    client = new LlamaClient(server.port());
    labelTokens.clear();
    decisionInfo = null;
    tokenCounts.clear();
    mediaInfo = null;
  }

  /**
   * Asks the selected model's server whether it is a native decision model and, if so, reads its
   * decision head from the model file. On failure the model is released and the error rethrown.
   */
  public synchronized void detectMode() throws ExtensionException {
    LlamaClient c = liveClient();
    try {
      if (!c.isDecisionModel()) {
        decisionInfo = null;
        return;
      }
      DecisionInfo info = DecisionInfo.fromMetadata(GgufMetadata.read(Path.of(c.modelPath())));
      if (info.isLaya() && info.maxHeadTokens() <= 0) {
        throw new ExtensionException(
            "decision: this Laya model file has no max_head_tokens; cannot check prompt lengths.");
      }
      decisionInfo = info;
    } catch (ExtensionException e) {
      releaseModel();
      throw e;
    } catch (IOException | RuntimeException e) {
      ExtensionException failed = requestFailed(e);
      releaseModel();
      throw failed;
    }
  }

  /** True if the selected model is a native decision model. */
  public synchronized boolean decisionModel() {
    return decisionInfo != null;
  }

  /**
   * Probabilities of the labels as the answer of the selected native decision model, in label
   * order. A single label gets 1 without a request. For Laya, a cautious length check runs first.
   */
  public synchronized double[] choiceProbabilities(
      String instructions, String state, List<String> labels) throws ExtensionException {
    LlamaClient c = liveClient();
    if (labels.size() == 1) {
      return new double[] {1.0};
    }
    if (decisionInfo != null && decisionInfo.isLaya()) {
      int[] options = new int[labels.size()];
      for (int i = 0; i < options.length; i++) {
        options[i] = tokenCount(labels.get(i));
      }
      try {
        LayaBudget.check(tokenCount(instructions), options, labels, decisionInfo.maxHeadTokens());
      } catch (IllegalArgumentException e) {
        throw new ExtensionException(e.getMessage(), e);
      }
    }
    try {
      return c.choiceProbabilities(instructions, state, labels);
    } catch (IOException | RuntimeException e) {
      throw requestFailed(e);
    }
  }

  private int tokenCount(String text) throws ExtensionException {
    Integer cached = tokenCounts.get(text);
    if (cached != null) {
      return cached;
    }
    int n;
    try {
      n = liveClient().tokenize(text).length;
    } catch (IOException | RuntimeException e) {
      throw requestFailed(e);
    }
    tokenCounts.put(text, n);
    return n;
  }

  /** The id of the single token of {@code " " + label}, cached per model. */
  public synchronized int labelToken(String label) throws ExtensionException {
    Integer cached = labelTokens.get(label);
    if (cached != null) {
      return cached;
    }
    LlamaClient c = liveClient();
    int[] ids;
    try {
      ids = c.tokenize(" " + label);
    } catch (IOException | RuntimeException e) {
      throw requestFailed(e);
    }
    if (ids.length != 1) {
      throw new ExtensionException(
          "decision: label \"" + label + "\" is not a single token for this model.");
    }
    labelTokens.put(label, ids[0]);
    return ids[0];
  }

  /**
   * Probabilities of the labels as the next token after {@code prompt}, in label order. {@code
   * shared} is the start of the prompt that other prompts have too ({@link Prompt#shared}); the
   * server reads it once if it is long. A snapshot (PNG bytes, or null) is placed before the
   * prompt; the selected model must take pictures, and nothing is shared then.
   */
  public synchronized double[] labelProbabilities(
      String shared, String prompt, byte[] snapshot, List<String> labels)
      throws ExtensionException {
    LlamaClient c = liveClient();
    int[] ids = new int[labels.size()];
    for (int i = 0; i < ids.length; i++) {
      ids[i] = labelToken(labels.get(i));
    }
    try {
      if (snapshot == null) {
        return c.labelProbabilitiesAfter(shared, prompt, ids);
      }
      if (mediaInfo == null) {
        mediaInfo = c.mediaInfo();
      }
      if (!mediaInfo.vision() || mediaInfo.marker().isEmpty()) {
        throw new ExtensionException(NO_PICTURES);
      }
      return c.labelProbabilities(
          mediaInfo.marker() + prompt, Base64.getEncoder().encodeToString(snapshot), ids);
    } catch (ExtensionException e) {
      throw e;
    } catch (IOException | RuntimeException e) {
      throw requestFailed(e);
    }
  }

  /** Releases the selected model, if any, so the server stops when no workspace uses it. */
  public synchronized void releaseModel() {
    String key = modelKey;
    modelKey = null;
    launched = null;
    client = null;
    labelTokens.clear();
    decisionInfo = null;
    tokenCounts.clear();
    mediaInfo = null;
    if (key != null) {
      ServerRegistry.release(workspaceId, key);
    }
  }

  private LlamaClient liveClient() throws ExtensionException {
    if (client == null) {
      throw new ExtensionException(NO_MODEL);
    }
    if (!launched.process().isAlive()) {
      throw stopped();
    }
    return client;
  }

  /** A request failed: report a dead server as such, anything else as a request error. */
  private ExtensionException requestFailed(Exception e) {
    if (hasExited(launched.process())) {
      return stopped();
    }
    return Primitives.extensionError("llama-server request failed: ", e);
  }

  /** Releases the dead server so the next select-model starts a new one. */
  private ExtensionException stopped() {
    String tail = ProcessServerLauncher.tail(launched.log()); // before release deletes the log
    releaseModel();
    return new ExtensionException(
        "decision: llama-server stopped unexpectedly. Last log lines:\n" + tail);
  }

  private static boolean hasExited(Process p) {
    try {
      return p.waitFor(EXIT_WAIT_MILLIS, TimeUnit.MILLISECONDS);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      return !p.isAlive();
    }
  }
}
