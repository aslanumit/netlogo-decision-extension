package decision;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.MalformedURLException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;
import java.util.function.Function;
import org.nlogo.api.Argument;
import org.nlogo.api.Command;
import org.nlogo.api.Context;
import org.nlogo.api.ExtensionException;
import org.nlogo.api.LogoListBuilder;
import org.nlogo.api.Reporter;
import org.nlogo.api.Turtle;
import org.nlogo.api.World;
import org.nlogo.core.LogoList;
import org.nlogo.core.Syntax;
import org.nlogo.core.SyntaxJ;

/** NetLogo primitives of the decision extension. */
public final class Primitives {
  private Primitives() {}

  private static Turtle turtle(Context context) {
    return (Turtle) context.getAgent();
  }

  /** {@code decision:context text}. */
  public static final class SetContext implements Command {
    private final WorkspaceState state;

    public SetContext(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.StringType()});
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      String text = args[0].getString();
      synchronized (state) {
        state.context = text;
      }
    }
  }

  /** {@code decision:describe-state text}, turtle only. */
  public static final class DescribeState implements Command {
    private final WorkspaceState state;

    public DescribeState(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.StringType()}, "-T--");
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      String text = args[0].getString();
      Turtle t = turtle(context);
      synchronized (state) {
        state.entry(t).state = text;
      }
    }
  }

  /** {@code decision:include-properties list-of-names}, turtle only. */
  public static final class IncludeProperties implements Command {
    private final WorkspaceState state;

    public IncludeProperties(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.ListType()}, "-T--");
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      LogoList list = args[0].getList();
      List<String> names = new ArrayList<>();
      for (Object o : list.javaIterable()) {
        if (!(o instanceof String s)) {
          throw new ExtensionException("decision: properties must be a list of strings.");
        }
        names.add(s);
      }
      Turtle t = turtle(context);
      TurtleProperties.validate(t, names);
      synchronized (state) {
        state.entry(t).properties = List.copyOf(names);
      }
    }
  }

  /** {@code decision:prompt}, turtle only. */
  public static final class PromptReporter implements Reporter {
    private final WorkspaceState state;

    public PromptReporter(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.reporterSyntax(new int[] {}, Syntax.StringType(), "-T--");
    }

    @Override
    public Object report(Argument[] args, Context context) throws ExtensionException {
      return prompt(state, turtle(context));
    }
  }

  /** {@code decision:set-server-path path}: use this llama-server instead of the download. */
  public static final class SetServerPath implements Command {
    private final WorkspaceState state;

    public SetServerPath(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.StringType()});
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      String arg = args[0].getString();
      String path;
      try {
        path = absolutePath(context, arg).toString();
      } catch (IOException | RuntimeException e) {
        throw extensionError("invalid server path: ", e);
      }
      synchronized (state) {
        state.serverPathOverride = path;
      }
    }
  }

  /** {@code decision:set-projector file}: the projector for the next .gguf model; "" clears. */
  public static final class SetProjector implements Command {
    private final WorkspaceState state;

    public SetProjector(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.StringType()});
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      String arg = args[0].getString();
      Path path = null;
      if (!arg.isEmpty()) {
        try {
          path =
              ModelArgs.resolveProjector(
                  arg, attacher(context), Path.of(System.getProperty("user.home")));
        } catch (RuntimeException e) {
          throw extensionError("invalid projector path: ", e);
        }
      }
      synchronized (state) {
        state.projector = path;
      }
    }
  }

  /** {@code decision:set-snapshot-scale pixels}, observer only: pixels per patch of the view. */
  public static final class SetSnapshotScale implements Command {
    private final WorkspaceState state;

    public SetSnapshotScale(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.NumberType()}, "O---");
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      double scale = args[0].getDoubleValue();
      if (!(scale >= 1 && scale <= 128) || scale != Math.rint(scale)) {
        throw new ExtensionException(
            "decision: the snapshot scale must be a whole number between 1 and 128 pixels per"
                + " patch.");
      }
      synchronized (state) {
        state.snapshotScale = (int) scale;
        state.capturedView = null;
      }
    }
  }

  /**
   * {@code decision:set-snapshot-orientation name}, observer only: {@code "heading-up"} (the
   * default) or {@code "north-up"}, for later {@code look} calls.
   */
  public static final class SetSnapshotOrientation implements Command {
    private final WorkspaceState state;

    public SetSnapshotOrientation(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.StringType()}, "O---");
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      String name = args[0].getString();
      if (!name.equals("heading-up") && !name.equals("north-up")) {
        throw new ExtensionException(
            "decision: the snapshot orientation must be \"heading-up\" or \"north-up\".");
      }
      synchronized (state) {
        state.snapshotNorthUp = name.equals("north-up");
      }
    }
  }

  /** {@code decision:capture-view}: renders the whole view once, for later {@code look} calls. */
  public static final class CaptureView implements Command {
    private final WorkspaceState state;

    public CaptureView(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {});
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      int scale;
      synchronized (state) {
        scale = state.snapshotScale;
      }
      BufferedImage view;
      try {
        // not under the state lock: with the GUI the render waits for the event thread
        view = ViewCapture.render(context.workspace(), scale);
      } catch (RuntimeException e) {
        throw extensionError("cannot capture the view: ", e);
      }
      synchronized (state) {
        state.capturedView = view;
        state.capturedScale = scale;
      }
    }
  }

  /**
   * {@code decision:look radius}, turtle only: stores the turtle's snapshot of the captured view.
   */
  public static final class Look implements Command {
    private final WorkspaceState state;

    public Look(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.NumberType()}, "-T--");
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      double radius = args[0].getDoubleValue();
      World world = context.world();
      int limit = (Math.min(world.worldWidth(), world.worldHeight()) - 1) / 2;
      if (!(radius >= 0 && radius <= limit)) {
        throw new ExtensionException(
            "decision: the look radius must be between 0 and " + limit + " in this world.");
      }
      BufferedImage view;
      int scale;
      boolean northUp;
      synchronized (state) {
        view = state.capturedView;
        scale = state.capturedScale;
        northUp = state.snapshotNorthUp;
      }
      if (view == null) {
        throw new ExtensionException(
            "decision: no captured view. Call decision:capture-view first.");
      }
      if (view.getWidth() != world.worldWidth() * scale
          || view.getHeight() != world.worldHeight() * scale) {
        throw new ExtensionException(
            "decision: the world changed since decision:capture-view. Call it again.");
      }
      Turtle t = turtle(context);
      int side = (2 * (int) Math.ceil(radius) + 1) * scale;
      byte[] png;
      try {
        png =
            Snapshot.png(
                Snapshot.crop(
                    view,
                    (t.xcor() - (world.minPxcor() - 0.5)) * scale,
                    ((world.maxPycor() + 0.5) - t.ycor()) * scale,
                    northUp ? 0 : t.heading(),
                    side,
                    (radius + 0.5) * scale,
                    world.wrappingAllowedInX(),
                    world.wrappingAllowedInY()));
      } catch (IOException | RuntimeException e) {
        throw extensionError("cannot make the snapshot: ", e);
      }
      synchronized (state) {
        WorkspaceState.TurtleEntry entry = state.entry(t);
        entry.snapshot = png;
        entry.snapshotSide = side;
      }
    }
  }

  /** {@code decision:forget-look}, turtle only: removes the turtle's snapshot. */
  public static final class ForgetLook implements Command {
    private final WorkspaceState state;

    public ForgetLook(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {}, "-T--");
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      Turtle t = turtle(context);
      synchronized (state) {
        WorkspaceState.TurtleEntry entry = state.turtles.get(t);
        if (entry != null) {
          entry.snapshot = null;
          entry.snapshotSide = 0;
        }
      }
    }
  }

  /** {@code decision:export-look file}, turtle only: writes the turtle's snapshot as a PNG. */
  public static final class ExportLook implements Command {
    private final WorkspaceState state;

    public ExportLook(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.StringType()}, "-T--");
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      String arg = args[0].getString();
      Turtle t = turtle(context);
      byte[] png;
      synchronized (state) {
        WorkspaceState.TurtleEntry entry = state.turtles.get(t);
        png = entry == null ? null : entry.snapshot;
      }
      if (png == null) {
        throw new ExtensionException(
            "decision: this turtle has no snapshot. Call decision:look first.");
      }
      try {
        Files.write(absolutePath(context, arg), png);
      } catch (IOException | RuntimeException e) {
        throw extensionError("cannot write the snapshot: ", e);
      }
    }
  }

  /** Resolves a path against the model's folder, as NetLogo's file primitives do. */
  private static Function<String, String> attacher(Context context) {
    return p -> {
      try {
        return context.attachCurrentDirectory(p);
      } catch (MalformedURLException e) {
        throw new UncheckedIOException(e);
      }
    };
  }

  /** {@code decision:select-model model}: a .gguf path or a Hugging Face reference. */
  public static final class SelectModel implements Command {
    private final WorkspaceState state;

    public SelectModel(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.commandSyntax(new int[] {Syntax.StringType()});
    }

    @Override
    public void perform(Argument[] args, Context context) throws ExtensionException {
      String arg = args[0].getString();
      try {
        select(arg, context);
      } catch (ExtensionException e) {
        throw e;
      } catch (IOException | RuntimeException e) {
        throw extensionError("cannot select model: ", e);
      }
    }

    private void select(String arg, Context context) throws ExtensionException, IOException {
      Path projector;
      synchronized (state) {
        projector = state.projector;
      }
      List<String> modelArgs =
          ModelArgs.withProjector(ModelArgs.resolve(arg, attacher(context)), projector);
      Consumer<String> progress = progress(context);
      Path binary = serverBinary(progress);
      String key = ModelArgs.registryKey(modelArgs, binary);
      synchronized (state) {
        if (state.holdsLive(key)) {
          return;
        }
        state.releaseModel();
        Path cache = DecisionExtension.cacheRoot();
        ServerLauncher launcher = new ProcessServerLauncher(cache.resolve("servers.pids"));
        // acquire holds the registry monitor and the launcher takes it again: launch on this thread
        ServerLauncher.Launched server =
            ServerRegistry.acquire(
                state.workspaceId,
                key,
                () -> {
                  progress.accept(
                      "decision: starting llama-server with "
                          + String.join(" ", modelArgs)
                          + "...");
                  try {
                    return launcher.launch(binary, modelArgs, cache.resolve("logs"), progress);
                  } catch (IOException e) {
                    throw new UncheckedIOException(e);
                  }
                });
        state.useModel(key, server);
        state.detectMode();
      }
    }

    /** Prints a progress line to stderr and, where possible, to the Command Center. */
    private static Consumer<String> progress(Context context) {
      return line -> {
        System.err.println(line);
        try {
          context
              .workspace()
              .outputObject(line, null, true, false, org.nlogo.api.OutputDestinationJ.NORMAL());
        } catch (RuntimeException | LinkageError e) {
          // no visible output here (or the API differs in this NetLogo): stderr is enough
        }
      };
    }

    private Path serverBinary(Consumer<String> progress) throws IOException {
      String override;
      synchronized (state) {
        override = state.serverPathOverride;
      }
      if (override != null) {
        return Path.of(override);
      }
      Path cache = DecisionExtension.cacheRoot();
      ServerInstaller.Asset asset =
          ServerInstaller.assetFor(System.getProperty("os.name"), System.getProperty("os.arch"));
      if (!ServerInstaller.isInstalled(cache, asset)) {
        progress.accept("decision: downloading llama-server (" + asset.name() + ")...");
      }
      return ServerInstaller.ensureInstalled(cache, ServerInstaller.DEFAULT_BASE_URL, asset);
    }
  }

  /** {@code decision:probabilities labels}, turtle only. */
  public static final class Probabilities implements Reporter {
    private final WorkspaceState state;

    public Probabilities(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.reporterSyntax(new int[] {Syntax.ListType()}, Syntax.ListType(), "-T--");
    }

    @Override
    public Object report(Argument[] args, Context context) throws ExtensionException {
      List<String> labels = labels(args[0]);
      double[] p = probabilities(state, turtle(context), labels);
      LogoListBuilder list = new LogoListBuilder();
      for (double v : p) {
        list.add(Double.valueOf(v));
      }
      return list.toLogoList();
    }
  }

  /** {@code decision:pick labels}, turtle only: the most probable label, ties broken by RNG. */
  public static final class Pick implements Reporter {
    private final WorkspaceState state;

    public Pick(WorkspaceState state) {
      this.state = state;
    }

    @Override
    public Syntax getSyntax() {
      return SyntaxJ.reporterSyntax(new int[] {Syntax.ListType()}, Syntax.StringType(), "-T--");
    }

    @Override
    public Object report(Argument[] args, Context context) throws ExtensionException {
      List<String> labels = labels(args[0]);
      double[] p = probabilities(state, turtle(context), labels);
      try {
        return labels.get(Readout.argmax(p, n -> context.getRNG().nextInt(n)));
      } catch (IllegalArgumentException e) {
        throw new ExtensionException(e.getMessage(), e);
      }
    }
  }

  /** The context, properties line, state text and snapshot of a turtle's prompt. */
  private record Parts(
      String context, String propertiesLine, String state, byte[] snapshot, int snapshotSide) {}

  private static Parts parts(WorkspaceState state, Turtle t) throws ExtensionException {
    String ctx;
    String stateText;
    List<String> props;
    byte[] snapshot;
    int side;
    synchronized (state) {
      WorkspaceState.TurtleEntry e = state.turtles.get(t);
      ctx = state.context;
      stateText = e == null ? "" : e.state;
      props = e == null ? List.of() : e.properties;
      snapshot = e == null ? null : e.snapshot;
      side = e == null ? 0 : e.snapshotSide;
    }
    return new Parts(ctx, TurtleProperties.line(t, props), stateText, snapshot, side);
  }

  /**
   * The prompt the turtle would send; for a native decision model, its question and then its state.
   * A turtle with a snapshot gets a first line that names the picture's size.
   */
  private static String prompt(WorkspaceState state, Turtle t) throws ExtensionException {
    Parts p = parts(state, t);
    String picture =
        p.snapshot() == null ? "" : Prompt.snapshotLine(p.snapshotSide(), p.snapshotSide()) + "\n";
    if (state.decisionModel()) {
      return picture
          + Prompt.decisionPrompt(
              Prompt.instructions(p.context()),
              Prompt.decisionState(p.propertiesLine(), p.state()));
    }
    return picture + Prompt.assemble(p.context(), p.propertiesLine(), p.state());
  }

  /** The labels' probabilities for the turtle, from whichever path the selected model uses. */
  private static double[] probabilities(WorkspaceState state, Turtle t, List<String> labels)
      throws ExtensionException {
    Parts p = parts(state, t);
    if (state.decisionModel()) {
      if (p.snapshot() != null) {
        throw new ExtensionException(
            "decision: snapshots are not supported for native decision models.");
      }
      return state.choiceProbabilities(
          Prompt.instructions(p.context()),
          Prompt.decisionState(p.propertiesLine(), p.state()),
          labels);
    }
    return state.labelProbabilities(
        Prompt.shared(p.context()),
        Prompt.assemble(p.context(), p.propertiesLine(), p.state()),
        p.snapshot(),
        labels);
  }

  /** The labels argument as validated strings. */
  private static List<String> labels(Argument arg) throws ExtensionException {
    List<Object> raw = new ArrayList<>();
    for (Object o : arg.getList().javaIterable()) {
      raw.add(o);
    }
    try {
      return Readout.validateLabels(raw);
    } catch (IllegalArgumentException e) {
      throw new ExtensionException(e.getMessage(), e);
    }
  }

  private static Path absolutePath(Context context, String path) throws IOException {
    return Path.of(context.attachCurrentDirectory(path)).toAbsolutePath().normalize();
  }

  /**
   * Wraps any exception as an {@link ExtensionException} with the "decision: " prefix. A message
   * that already has the prefix is kept as is; others get the prefix and {@code what} before them.
   */
  static ExtensionException extensionError(String what, Exception e) {
    Exception cause = e;
    if (e instanceof UncheckedIOException u && u.getCause() != null) {
      cause = u.getCause();
    }
    String message = cause.getMessage();
    if (message == null || message.isEmpty()) {
      message = cause.toString();
    }
    if (!message.startsWith("decision: ")) {
      message = "decision: " + what + message;
    }
    return new ExtensionException(message, cause);
  }
}
