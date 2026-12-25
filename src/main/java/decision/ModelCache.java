package decision;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Lists the GGUF models in the Hugging Face cache that {@code llama-server -hf} downloads into. The
 * rules follow llama.cpp b11960 ({@code common/hf-cache.cpp} and {@code common/download.cpp}), so
 * the list holds the files that {@code decision:select-model "user/repo:TAG"} loads from the cache.
 * Bump these rules together with {@link ServerInstaller#RELEASE}.
 */
public final class ModelCache {
  /** One listed model: the shown name, its size on disk and the text the Copy button copies. */
  public record Model(String name, long bytes, String copyText) {}

  private static final Pattern SPLIT =
      Pattern.compile("^(.+)-([0-9]{5})-of-([0-9]{5})$", Pattern.CASE_INSENSITIVE);
  private static final Pattern TAG = Pattern.compile("[-.]([A-Z0-9_]+)$", Pattern.CASE_INSENSITIVE);
  private static final Pattern COMMIT = Pattern.compile("[0-9A-Fa-f]{40}");

  /**
   * Tags safe to copy as {@code repo:TAG}. Online, llama-server matches {@code TAG[.-]} against the
   * repo's whole current file list, which the window cannot see, so a tag that is really part of
   * the model name ({@code 1B}, {@code IT}) could pick another file. {@code F16} is left out: its
   * pattern also matches {@code BF16} files.
   */
  private static final Pattern QUANT =
      Pattern.compile("I?Q[1-8](_[A-Z0-9]+)*|TQ[12]_0|MXFP4|NVFP4|BF16|F32");

  private static final List<String> NOT_MODEL =
      List.of("imatrix", "mmproj", "mtp-", "dflash-", "eagle3-", "dspark-");
  private static final String[] UNITS = {"KB", "MB", "GB", "TB"};
  private static final String GGUF = ".gguf";
  private static final String REPO_PREFIX = "models--";

  private ModelCache() {}

  /** The cache folder for this process's environment, as {@code llama-server} would find it. */
  public static Path cacheDir() {
    boolean windows = System.getProperty("os.name", "").startsWith("Windows");
    return cacheDir(System.getenv(), windows, Path.of(System.getProperty("user.home")));
  }

  /**
   * b11960 {@code get_cache_directory}: the first non-empty variable wins, else the home folder.
   */
  public static Path cacheDir(Map<String, String> env, boolean windows, Path userHome) {
    String[][] entries = {
      {"LLAMA_CACHE"},
      {"HF_HUB_CACHE"},
      {"HUGGINGFACE_HUB_CACHE"},
      {"HF_HOME", "hub"},
      {"XDG_CACHE_HOME", "huggingface", "hub"},
      {windows ? "USERPROFILE" : "HOME", ".cache", "huggingface", "hub"}
    };
    for (String[] entry : entries) {
      String base = env.get(entry[0]);
      if (base != null && !base.isEmpty()) {
        Path path = Path.of(base);
        for (int i = 1; i < entry.length; i++) {
          path = path.resolve(entry[i]);
        }
        return path;
      }
    }
    return userHome.resolve(".cache").resolve("huggingface").resolve("hub");
  }

  /**
   * The models in {@code cacheDir}, sorted by name (case-insensitive). Never throws: a missing
   * folder gives an empty list and unreadable entries are skipped.
   */
  public static List<Model> scan(Path cacheDir) {
    return scan(cacheDir, Map.of());
  }

  /**
   * {@link #scan(Path)}, where a model of a repo in {@code remoteNames} (repo -> part-1 path -> row
   * name, from {@link ModelHub#namesByRepo}) gets {@code repo:TAG} only if the repo's current file
   * list online gives it that name too: online, {@code -hf repo:TAG} picks from that list.
   */
  public static List<Model> scan(Path cacheDir, Map<String, Map<String, String>> remoteNames) {
    List<Model> models = new ArrayList<>();
    for (Found f : find(cacheDir, remoteNames)) {
      models.add(f.model());
    }
    models.sort(
        Comparator.comparing(Model::name, String.CASE_INSENSITIVE_ORDER)
            .thenComparing(Model::name));
    return models;
  }

  /**
   * Deletes the model that {@link #scan(Path, Map)} lists as {@code name} (see {@link
   * ModelDeleter}). {@code running} are the {@link ModelArgs#registryKey}s of this process's
   * servers; a model of a repo that one of them uses is not deleted.
   */
  static void delete(
      Path cacheDir,
      Map<String, Map<String, String>> remoteNames,
      String name,
      List<String> running)
      throws IOException {
    for (Found f : find(cacheDir, remoteNames)) {
      if (f.model().name().equals(name)) {
        for (String key : running) {
          if (key.contains(f.repo()) || key.contains(f.folder().getFileName().toString())) {
            throw new IOException(
                "decision: this model is loaded. Close the NetLogo model that uses it, or select"
                    + " another model there, and try again.");
          }
        }
        try {
          ModelDeleter.delete(cacheDir, f.folder(), f.paths());
        } catch (IOException | RuntimeException e) {
          throw new IOException("decision: cannot delete " + name + ": " + e, e);
        }
        return;
      }
    }
  }

  /** A listed model with its repo, the repo's folder in the cache and its files' paths there. */
  private record Found(Model model, String repo, Path folder, List<String> paths) {}

  private static List<Found> find(Path cacheDir, Map<String, Map<String, String>> remoteNames) {
    List<Found> models = new ArrayList<>();
    try (DirectoryStream<Path> repos = Files.newDirectoryStream(cacheDir)) {
      for (Path dir : repos) {
        try {
          scanRepo(dir, remoteNames, models);
        } catch (IOException | RuntimeException e) {
          // an unreadable repo folder is left out
        }
      }
    } catch (IOException | RuntimeException e) {
      // a missing or unreadable cache folder has no models
    }
    return models;
  }

  /** Size with decimal units: {@code 999 B}, {@code 1.5 GB}, {@code 804 MB}. */
  public static String formatSize(long bytes) {
    if (bytes < 1000) {
      return bytes + " B";
    }
    double value = bytes;
    int unit = -1;
    while (value >= 1000 && unit < UNITS.length - 1) {
      value /= 1000;
      unit++;
    }
    return value < 10
        ? String.format(Locale.ROOT, "%.1f %s", value, UNITS[unit])
        : Math.round(value) + " " + UNITS[unit];
  }

  /** A path NetLogo code can hold in a string literal: {@code \} would start an escape there. */
  public static String netLogoPathText(String absolutePath) {
    return absolutePath.replace('\\', '/');
  }

  /** One model file: its path in the repo, the file, and its split position. */
  private record Part(String path, Path file, String base, int index, int count) {}

  private static void scanRepo(
      Path dir, Map<String, Map<String, String>> remoteNames, List<Found> out) throws IOException {
    String folder = dir.getFileName().toString();
    if (!folder.startsWith(REPO_PREFIX) || !Files.isDirectory(dir)) {
      return;
    }
    // b11960 folder_name_to_repo, is_valid_repo_id
    String repo = folder.substring(REPO_PREFIX.length()).replace("--", "/");
    if (!isValidRepoId(repo)) {
      return;
    }
    String commit = cachedRef(dir.resolve("refs"));
    if (commit == null) {
      return;
    }
    Path snapshot = dir.resolve("snapshots").resolve(commit);
    if (!Files.isDirectory(snapshot)) {
      return;
    }
    List<Part> parts = modelParts(snapshot);
    List<String> firstParts = new ArrayList<>();
    for (Part p : parts) {
      if (p.index() == 1) {
        firstParts.add(p.path());
      }
    }
    for (Part first : parts) {
      if (first.index() != 1) {
        continue;
      }
      Long bytes = groupSize(first, parts);
      if (bytes == null) {
        continue;
      }
      String tag = tagOf(first.base());
      Map<String, String> known = remoteNames.get(repo);
      boolean online = known == null || (repo + ":" + tag).equals(known.get(first.path()));
      Model model;
      if (isQuantTag(tag) && countMatches(tag, firstParts) == 1 && online) {
        model = new Model(repo + ":" + tag, bytes, repo + ":" + tag);
      } else {
        String copy = netLogoPathText(first.file().toAbsolutePath().toString());
        model = new Model(repo + "/" + first.path(), bytes, copy);
      }
      List<String> paths = new ArrayList<>();
      for (Part p : parts) {
        if (p.count() == first.count() && p.base().equals(first.base())) {
          paths.add(p.path());
        }
      }
      out.add(new Found(model, repo, dir, paths));
    }
  }

  /** b11960 {@code get_cached_ref}: {@code refs/main}, else the first other valid ref. */
  private static String cachedRef(Path refs) throws IOException {
    if (!Files.isDirectory(refs)) {
      return null;
    }
    String main = commitIn(refs.resolve("main"));
    if (main != null) {
      return main;
    }
    try (Stream<Path> entries = Files.list(refs)) {
      for (Path ref : entries.sorted().toList()) {
        String commit = commitIn(ref);
        if (commit != null) {
          return commit;
        }
      }
    }
    return null;
  }

  /** The commit in a ref file, or null if the file is missing or does not hold a valid commit. */
  static String commitIn(Path ref) {
    if (!Files.isRegularFile(ref)) {
      return null;
    }
    try (BufferedReader r = Files.newBufferedReader(ref, StandardCharsets.UTF_8)) {
      String line = r.readLine();
      return line != null && COMMIT.matcher(line).matches() ? line : null;
    } catch (IOException | RuntimeException e) {
      return null;
    }
  }

  /** The model files in the snapshot (b11960 {@code gguf_filename_is_model}), by path. */
  private static List<Part> modelParts(Path snapshot) throws IOException {
    Map<String, Path> files = new TreeMap<>();
    try (Stream<Path> walk = Files.walk(snapshot)) {
      walk.filter(p -> Files.isRegularFile(p, LinkOption.NOFOLLOW_LINKS) || Files.isSymbolicLink(p))
          .forEach(p -> files.put(relative(snapshot, p), p));
    }
    List<Part> parts = new ArrayList<>();
    for (Map.Entry<String, Path> e : files.entrySet()) {
      String path = e.getKey();
      if (!isModelFile(path)) {
        continue;
      }
      Split split = split(path);
      parts.add(new Part(path, e.getValue(), split.base(), split.index(), split.count()));
    }
    return parts;
  }

  /**
   * A model file's split position: the base name (no {@code .gguf}, no split suffix), part, parts.
   */
  record Split(String base, int index, int count) {}

  /** b11960 {@code get_gguf_split_info} for a path ending in {@code .gguf}. */
  static Split split(String path) {
    String prefix = path.substring(0, path.length() - GGUF.length());
    Matcher m = SPLIT.matcher(prefix);
    if (m.matches()) {
      return new Split(m.group(1), Integer.parseInt(m.group(2)), Integer.parseInt(m.group(3)));
    }
    return new Split(prefix, 1, 1);
  }

  /** The cache folder name of a repo: {@code models--<user>--<repo>}. */
  static String repoFolder(String repo) {
    return REPO_PREFIX + repo.replace("/", "--");
  }

  /** b11960 {@code gguf_filename_is_model}. */
  static boolean isModelFile(String path) {
    if (!path.endsWith(GGUF)) {
      return false;
    }
    String name = path.substring(path.lastIndexOf('/') + 1);
    for (String keyword : NOT_MODEL) {
      if (name.contains(keyword)) {
        return false;
      }
    }
    return true;
  }

  /**
   * Total size of all parts of {@code first}'s model, or null if a part is missing or unreadable.
   */
  private static Long groupSize(Part first, List<Part> parts) {
    long total = 0;
    int found = 0;
    for (Part p : parts) {
      if (p.count() == first.count() && p.base().equals(first.base())) {
        try {
          total += Files.size(p.file());
        } catch (IOException | RuntimeException e) {
          return null;
        }
        found++;
      }
    }
    return found == first.count() ? total : null;
  }

  /** b11960 {@code get_gguf_split_info} tag of a split base name, uppercased; empty if none. */
  static String tagOf(String base) {
    Matcher m = TAG.matcher(base);
    return m.find() ? m.group(1).toUpperCase(Locale.ROOT) : "";
  }

  /**
   * True for the common quant tags that are safe to copy as {@code repo:TAG} (see {@code QUANT}).
   */
  static boolean isQuantTag(String tag) {
    return QUANT.matcher(tag).matches();
  }

  /** b11960 {@code find_best_model}: {@code -hf repo:TAG} can pick a file whose path matches. */
  static boolean matchesTag(String path, String tag) {
    return Pattern.compile(Pattern.quote(tag) + "[.-]", Pattern.CASE_INSENSITIVE)
        .matcher(path)
        .find();
  }

  /** How many first parts {@code -hf repo:TAG} could pick. */
  private static int countMatches(String tag, List<String> firstParts) {
    int n = 0;
    for (String path : firstParts) {
      if (matchesTag(path, tag)) {
        n++;
      }
    }
    return n;
  }

  private static String relative(Path root, Path file) {
    StringBuilder sb = new StringBuilder();
    for (Path part : root.relativize(file)) {
      if (sb.length() > 0) {
        sb.append('/');
      }
      sb.append(part);
    }
    return sb.toString();
  }

  /** b11960 {@code is_valid_repo_id}. */
  static boolean isValidRepoId(String id) {
    if (id.isEmpty() || id.length() > 256) {
      return false;
    }
    int slashes = 0;
    boolean special = true;
    for (int i = 0; i < id.length(); i++) {
      char c = id.charAt(i);
      if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') {
        special = false;
      } else if (c == '/' || c == '.' || c == '-') {
        if (special) {
          return false;
        }
        if (c == '/') {
          slashes++;
        }
        special = true;
      } else {
        return false;
      }
    }
    return !special && slashes == 1;
  }
}
