package decision;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.function.Function;
import java.util.regex.Pattern;
import org.nlogo.api.ExtensionException;

/** Turns the argument of {@code decision:select-model} into llama-server model arguments. */
public final class ModelArgs {
  private static final Pattern HF_REFERENCE = Pattern.compile("^[\\w.-]+/[\\w.-]+(:[\\w.-]+)?$");

  private ModelArgs() {}

  /** {@link #resolve(String, Function, Path)} with the user's home folder. */
  public static List<String> resolve(String arg, Function<String, String> attachCurrentDirectory)
      throws ExtensionException {
    return resolve(arg, attachCurrentDirectory, Path.of(System.getProperty("user.home")));
  }

  /**
   * Returns {@code ["-m", <absolute path>]} for an existing {@code .gguf} file, or {@code ["-hf",
   * arg]} for a Hugging Face {@code <user>/<repo>[:quant]} reference, with the extra arguments of a
   * recommended model ({@link ModelHub#CURATED}). A path starting with {@code ~/} is taken relative
   * to {@code home}; any other path is resolved with {@code attachCurrentDirectory}.
   */
  public static List<String> resolve(
      String arg, Function<String, String> attachCurrentDirectory, Path home)
      throws ExtensionException {
    if (arg.toLowerCase(Locale.ROOT).endsWith(".gguf")) {
      Path path =
          (arg.startsWith("~/")
                  ? home.resolve(arg.substring(2))
                  : Path.of(attachCurrentDirectory.apply(arg)))
              .toAbsolutePath()
              .normalize();
      if (!Files.isRegularFile(path)) {
        throw new ExtensionException("decision: model file not found: " + path);
      }
      return List.of("-m", path.toString());
    }
    if (HF_REFERENCE.matcher(arg).matches()) {
      List<String> args = new ArrayList<>(List.of("-hf", arg));
      args.addAll(ModelHub.serverArgs(arg));
      return List.copyOf(args);
    }
    throw new ExtensionException(
        "decision: model must be a .gguf path or a Hugging Face <user>/<repo>[:quant] reference.");
  }

  /**
   * The absolute path of a projector file given to {@code decision:set-projector}, by the path
   * rules of {@link #resolve(String, Function, Path)}.
   */
  public static Path resolveProjector(
      String arg, Function<String, String> attachCurrentDirectory, Path home)
      throws ExtensionException {
    if (!arg.toLowerCase(Locale.ROOT).endsWith(".gguf")) {
      throw new ExtensionException("decision: the projector must be a .gguf file.");
    }
    Path path =
        (arg.startsWith("~/")
                ? home.resolve(arg.substring(2))
                : Path.of(attachCurrentDirectory.apply(arg)))
            .toAbsolutePath()
            .normalize();
    if (!Files.isRegularFile(path)) {
      throw new ExtensionException("decision: projector file not found: " + path);
    }
    return path;
  }

  /**
   * The model arguments with {@code --mmproj <projector>} added, for a model given as a file
   * ({@code -m}) and a projector that is not null. A Hugging Face reference is left as it is:
   * llama-server fetches the repository's projector itself.
   */
  public static List<String> withProjector(List<String> modelArgs, Path projector) {
    if (projector == null || modelArgs.isEmpty() || !modelArgs.get(0).equals("-m")) {
      return modelArgs;
    }
    List<String> args = new ArrayList<>(modelArgs);
    args.add("--mmproj");
    args.add(projector.toString());
    return List.copyOf(args);
  }

  /** The JVM-wide registry key of a model served by a binary. */
  public static String registryKey(List<String> modelArgs, Path binary) {
    return String.join(" ", modelArgs) + " @ " + binary;
  }
}
