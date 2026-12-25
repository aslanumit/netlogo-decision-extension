package decision;

import com.eclipsesource.json.Json;
import com.eclipsesource.json.JsonArray;
import com.eclipsesource.json.JsonObject;
import com.eclipsesource.json.JsonValue;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.net.URI;
import java.net.URISyntaxException;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.channels.ClosedByInterruptException;
import java.nio.charset.StandardCharsets;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.function.BooleanSupplier;
import java.util.regex.Pattern;

/**
 * The GGUF models of a Hugging Face account, read from the public API, and their download into the
 * Hugging Face cache the way llama.cpp b11960 {@code llama-server -hf} writes it. The llama.cpp
 * rules for model files, splits and tags come from {@link ModelCache}.
 */
public final class ModelHub {
  /** The account whose models the Decision Models window offers. */
  public static final String AUTHOR = "umitaslan";

  /** System property that replaces {@link #AUTHOR} (for checks before models are published). */
  public static final String AUTHOR_PROPERTY = "decision.models.author";

  /** The Hugging Face site; every method takes the base as a parameter so tests can fake it. */
  public static final URI DEFAULT_BASE = URI.create("https://huggingface.co/");

  /** A file of a repo at one commit; {@code oid} is the SHA-256 for LFS files, else the git oid. */
  public record RemoteFile(String path, String oid, long size, boolean lfs) {}

  /** One downloadable model: its parts (split order), total size, and every file of the commit. */
  public record Remote(
      String repo,
      String commit,
      String name,
      List<RemoteFile> parts,
      long bytes,
      List<RemoteFile> repoFiles) {}

  /** Download progress: bytes done of the model's total; called on the downloading thread. */
  public interface Progress {
    void update(long done, long total);
  }

  /** Makes {@code link} point at {@code target} (a relative path); tests make it fail. */
  public interface Linker {
    void link(Path link, Path target) throws IOException;
  }

  /** The production {@link Linker}: a symbolic link, as llama.cpp's {@code finalize_file}. */
  public static final Linker SYMLINK = (link, target) -> Files.createSymbolicLink(link, target);

  private static final Pattern COMMIT = Pattern.compile("[0-9a-f]{40}");
  private static final int PROGRESS_STEP = 64 * 1024;
  private static final String TEMP_INFIX = ".decision-";
  private static final String TEMP_SUFFIX = ".part";
  private static final Pattern OID = Pattern.compile("[0-9a-f]{40}|[0-9a-f]{64}");
  private static final Duration CONNECT_TIMEOUT = Duration.ofSeconds(30);

  /** How long a request may wait for response headers (not for the body of a download). */
  static final Duration REQUEST_TIMEOUT = Duration.ofSeconds(30);

  private ModelHub() {}

  /** {@link #AUTHOR}, or the value of {@link #AUTHOR_PROPERTY} if set. */
  public static String author() {
    String a = System.getProperty(AUTHOR_PROPERTY);
    return a != null && !a.isBlank() ? a.strip() : AUTHOR;
  }

  /** The repo's page on the site. */
  public static URI pageUrl(URI base, String repo) {
    return base.resolve(repo);
  }

  /** The GGUF models of {@code author}'s public repos, sorted by name (case-insensitive). */
  public static List<Remote> list(URI base, String author) throws IOException {
    return list(base, author, REQUEST_TIMEOUT);
  }

  /** {@link #list(URI, String)} with a given wait for response headers. */
  static List<Remote> list(URI base, String author, Duration timeout) throws IOException {
    try {
      String query = "api/models?author=" + URLEncoder.encode(author, StandardCharsets.UTF_8);
      JsonArray repos = Json.parse(get(base.resolve(query + "&full=true"), timeout)).asArray();
      List<Remote> out = new ArrayList<>();
      for (JsonValue v : repos) {
        JsonObject repo = v.asObject();
        String id = repo.getString("id", "");
        String sha = repo.getString("sha", "");
        if (hasModelFile(repo.get("siblings"))) {
          out.addAll(rows(base, id, sha, timeout));
        }
      }
      out.sort(
          Comparator.comparing(Remote::name, String.CASE_INSENSITIVE_ORDER)
              .thenComparing(Remote::name));
      return out;
    } catch (IOException | RuntimeException e) {
      throw new IOException(
          "decision: cannot list models on huggingface.co/" + author + ": " + reason(e), e);
    }
  }

  /** Repo -> (part-1 path -> row name), for naming the cached copies of these models. */
  public static Map<String, Map<String, String>> namesByRepo(List<Remote> remotes) {
    Map<String, Map<String, String>> names = new HashMap<>();
    for (Remote r : remotes) {
      names.computeIfAbsent(r.repo(), k -> new HashMap<>()).put(r.parts().get(0).path(), r.name());
    }
    return names;
  }

  /** The models of one repo at one commit. */
  public static List<Remote> listRepo(URI base, String repo, String commit) throws IOException {
    try {
      return rows(base, repo, commit, REQUEST_TIMEOUT);
    } catch (IOException | RuntimeException e) {
      throw new IOException("decision: cannot list models in " + repo + ": " + reason(e), e);
    }
  }

  /**
   * True if the model loads from the cache offline: {@code refs/main} holds its commit and every
   * part has its {@code snapshots/<commit>/} entry.
   */
  public static boolean isDownloaded(Path cacheDir, Remote model) {
    Path dir = cacheDir.resolve(ModelCache.repoFolder(model.repo()));
    if (!model.commit().equals(ModelCache.commitIn(dir.resolve("refs").resolve("main")))) {
      return false;
    }
    Path snapshot = dir.resolve("snapshots").resolve(model.commit());
    for (RemoteFile part : model.parts()) {
      if (!Files.exists(snapshot.resolve(part.path()))) {
        return false;
      }
    }
    return true;
  }

  /** {@link #download(URI, Path, Remote, Progress, BooleanSupplier, Linker)} with symlinks. */
  public static boolean download(
      URI base, Path cacheDir, Remote model, Progress progress, BooleanSupplier cancelled)
      throws IOException {
    return download(base, cacheDir, model, progress, cancelled, SYMLINK);
  }

  /**
   * Downloads {@code model} into the cache as {@code llama-server -hf} would: each missing part
   * goes to a temporary file of its own, is checked against the published size and SHA-256 and
   * moved to {@code blobs/<oid>}; then every part gets its {@code snapshots/<commit>/} entry (a
   * relative symlink, or the blob itself if links fail), {@code refs/main} gets the commit, and the
   * repo's other model files whose blobs are cached get their entries too.
   *
   * @return true when done, false when {@code cancelled} turned true (no file is left half-written)
   */
  public static boolean download(
      URI base,
      Path cacheDir,
      Remote model,
      Progress progress,
      BooleanSupplier cancelled,
      Linker linker)
      throws IOException {
    return download(base, cacheDir, model, progress, cancelled, linker, REQUEST_TIMEOUT);
  }

  /** The download with a given wait for response headers. */
  static boolean download(
      URI base,
      Path cacheDir,
      Remote model,
      Progress progress,
      BooleanSupplier cancelled,
      Linker linker,
      Duration timeout)
      throws IOException {
    Path dir = cacheDir.resolve(ModelCache.repoFolder(model.repo()));
    Path blobs = dir.resolve("blobs");
    Path snapshot = dir.resolve("snapshots").resolve(model.commit());
    HttpClient http = client();
    long done = 0;
    for (RemoteFile part : model.parts()) {
      if (cancelled.getAsBoolean()) {
        return false;
      }
      Path blob = blobs.resolve(part.oid());
      if (!Files.exists(snapshot.resolve(part.path())) && !Files.exists(blob)) {
        if (!fetch(http, base, model, part, blobs, done, progress, cancelled, timeout)) {
          return false;
        }
      }
      done += part.size();
      progress.update(done, model.bytes());
    }
    for (RemoteFile part : model.parts()) {
      link(linker, snapshot.resolve(part.path()), blobs.resolve(part.oid()));
    }
    writeMainRef(dir.resolve("refs"), model.commit());
    for (RemoteFile f : model.repoFiles()) {
      Path entry = snapshot.resolve(f.path());
      Path blob = blobs.resolve(f.oid());
      if (ModelCache.isModelFile(f.path()) && !Files.exists(entry) && Files.exists(blob)) {
        try {
          link(linker, entry, blob);
        } catch (IOException e) {
          // best effort: that model just stays out of the downloaded list
        }
      }
    }
    return true;
  }

  /** Downloads one part to {@code blobs/<oid>}; false if cancelled. */
  private static boolean fetch(
      HttpClient http,
      URI base,
      Remote model,
      RemoteFile part,
      Path blobs,
      long done,
      Progress progress,
      BooleanSupplier cancelled,
      Duration timeout)
      throws IOException {
    Files.createDirectories(blobs);
    deleteStaleTemps(blobs, part.oid());
    Path tmp = blobs.resolve(part.oid() + TEMP_INFIX + UUID.randomUUID() + TEMP_SUFFIX);
    try {
      URI uri = resolve(base, model.repo() + "/resolve/" + model.commit() + "/" + part.path());
      HttpResponse<InputStream> resp =
          http.send(
              HttpRequest.newBuilder(uri).timeout(timeout).GET().build(),
              HttpResponse.BodyHandlers.ofInputStream());
      MessageDigest sha = sha256();
      long got = 0;
      try (InputStream body = resp.body()) {
        if (resp.statusCode() != 200) {
          throw new IOException(
              "decision: download of " + model.name() + " failed: HTTP " + resp.statusCode());
        }
        try (OutputStream out = Files.newOutputStream(tmp)) {
          byte[] buf = new byte[8192];
          long reported = 0;
          int n;
          while ((n = body.read(buf)) != -1) {
            out.write(buf, 0, n);
            sha.update(buf, 0, n);
            got += n;
            if (got - reported >= PROGRESS_STEP) {
              progress.update(done + got, model.bytes());
              reported = got;
            }
            if (cancelled.getAsBoolean()) {
              return false;
            }
          }
        }
      }
      if (got != part.size()) {
        throw new IOException(
            "decision: size mismatch for "
                + part.path()
                + ": expected "
                + part.size()
                + " bytes, got "
                + got);
      }
      if (part.lfs() && !HexFormat.of().formatHex(sha.digest()).equals(part.oid())) {
        throw new IOException("decision: checksum mismatch for " + part.path());
      }
      Path blob = blobs.resolve(part.oid());
      if (!Files.exists(blob)) {
        Files.move(tmp, blob, StandardCopyOption.ATOMIC_MOVE);
      }
      return true;
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      return false;
    } catch (IOException | RuntimeException e) {
      if (cancelled.getAsBoolean()
          || Thread.currentThread().isInterrupted()
          || causedByInterrupt(e)) {
        return false;
      }
      String m = e.getMessage();
      if (m != null && m.startsWith("decision: ")) {
        throw e;
      }
      throw new IOException("decision: download of " + model.name() + " failed: " + reason(e), e);
    } finally {
      Files.deleteIfExists(tmp);
    }
  }

  /** True if {@code e} comes from an interrupt of the downloading thread (a cancel). */
  private static boolean causedByInterrupt(Throwable e) {
    for (Throwable t = e; t != null; t = t.getCause()) {
      if (t instanceof InterruptedException
          || t instanceof InterruptedIOException
          || t instanceof ClosedByInterruptException) {
        return true;
      }
    }
    return false;
  }

  /** Temporary files of earlier, interrupted downloads of this blob. */
  private static void deleteStaleTemps(Path blobs, String oid) throws IOException {
    try (DirectoryStream<Path> stale =
        Files.newDirectoryStream(blobs, oid + TEMP_INFIX + "*" + TEMP_SUFFIX)) {
      for (Path p : stale) {
        Files.deleteIfExists(p);
      }
    }
  }

  /** b11960 {@code finalize_file}: a relative symlink, or the blob moved there if links fail. */
  private static void link(Linker linker, Path entry, Path blob) throws IOException {
    if (Files.exists(entry)) {
      return;
    }
    Files.deleteIfExists(entry); // a broken link left by a deleted blob
    Files.createDirectories(entry.getParent());
    try {
      linker.link(entry, entry.getParent().relativize(blob));
    } catch (IOException | UnsupportedOperationException e) {
      if (!Files.exists(entry)) {
        Files.move(blob, entry, StandardCopyOption.ATOMIC_MOVE);
      }
    }
  }

  private static void writeMainRef(Path refs, String commit) throws IOException {
    Files.createDirectories(refs);
    Path tmp = refs.resolve("main" + TEMP_INFIX + UUID.randomUUID() + TEMP_SUFFIX);
    try {
      Files.writeString(tmp, commit, StandardCharsets.UTF_8);
      Files.move(
          tmp,
          refs.resolve("main"),
          StandardCopyOption.ATOMIC_MOVE,
          StandardCopyOption.REPLACE_EXISTING);
    } finally {
      Files.deleteIfExists(tmp);
    }
  }

  private static MessageDigest sha256() throws IOException {
    try {
      return MessageDigest.getInstance("SHA-256");
    } catch (NoSuchAlgorithmException e) {
      throw new IOException("decision: SHA-256 unavailable: " + e, e);
    }
  }

  /** {@code base} resolved against a relative path, percent-encoding what a URI path needs. */
  private static URI resolve(URI base, String path) throws IOException {
    try {
      return base.resolve(new URI(null, null, path, null));
    } catch (URISyntaxException e) {
      throw new IOException("bad path " + path + ": " + e.getMessage(), e);
    }
  }

  private static boolean hasModelFile(JsonValue siblings) {
    if (siblings == null || !siblings.isArray()) {
      return false;
    }
    for (JsonValue s : siblings.asArray()) {
      if (s.isObject() && ModelCache.isModelFile(s.asObject().getString("rfilename", ""))) {
        return true;
      }
    }
    return false;
  }

  /** Rows of one repo; files with unsafe ids, commits or paths are skipped, as llama.cpp does. */
  private static List<Remote> rows(URI base, String repo, String commit, Duration timeout)
      throws IOException {
    List<Remote> out = new ArrayList<>();
    if (!ModelCache.isValidRepoId(repo) || !COMMIT.matcher(commit).matches()) {
      return out;
    }
    String tree = "api/models/" + repo + "/tree/" + commit + "?recursive=true";
    List<RemoteFile> files = new ArrayList<>();
    for (JsonValue v : Json.parse(get(base.resolve(tree), timeout)).asArray()) {
      RemoteFile f = remoteFile(v.asObject());
      if (f != null) {
        files.add(f);
      }
    }
    List<RemoteFile> models = new ArrayList<>();
    for (RemoteFile f : files) {
      if (ModelCache.isModelFile(f.path())) {
        models.add(f);
      }
    }
    for (RemoteFile first : models) {
      ModelCache.Split split = ModelCache.split(first.path());
      if (split.index() != 1) {
        continue;
      }
      List<RemoteFile> parts = parts(models, split);
      if (parts == null) {
        continue;
      }
      long bytes = 0;
      for (RemoteFile p : parts) {
        bytes += p.size();
      }
      String tag = ModelCache.tagOf(split.base());
      boolean exact = ModelCache.isQuantTag(tag) && first.path().equals(firstMatch(models, tag));
      String name = exact ? repo + ":" + tag : repo + "/" + first.path();
      out.add(new Remote(repo, commit, name, parts, bytes, List.copyOf(files)));
    }
    return out;
  }

  /** All parts of {@code split}'s model in order, or null if one is missing. */
  private static List<RemoteFile> parts(List<RemoteFile> models, ModelCache.Split split) {
    RemoteFile[] parts = new RemoteFile[split.count()];
    for (RemoteFile f : models) {
      ModelCache.Split s = ModelCache.split(f.path());
      if (s.count() == split.count() && s.base().equals(split.base()) && s.index() >= 1) {
        if (s.index() <= parts.length) {
          parts[s.index() - 1] = f;
        }
      }
    }
    for (RemoteFile p : parts) {
      if (p == null) {
        return null;
      }
    }
    return List.of(parts);
  }

  /** b11960 {@code find_best_model}: the first part-1 model file in tree order matching the tag. */
  private static String firstMatch(List<RemoteFile> models, String tag) {
    for (RemoteFile f : models) {
      if (ModelCache.split(f.path()).index() == 1 && ModelCache.matchesTag(f.path(), tag)) {
        return f.path();
      }
    }
    return null;
  }

  private static RemoteFile remoteFile(JsonObject o) {
    if (!"file".equals(o.getString("type", ""))) {
      return null;
    }
    String path = o.getString("path", "");
    if (!isSafePath(path)) {
      return null;
    }
    JsonValue lfs = o.get("lfs");
    RemoteFile f =
        lfs != null && lfs.isObject()
            ? new RemoteFile(
                path,
                lfs.asObject().getString("oid", ""),
                lfs.asObject().getLong("size", o.getLong("size", -1)),
                true)
            : new RemoteFile(path, o.getString("oid", ""), o.getLong("size", -1), false);
    return OID.matcher(f.oid()).matches() && f.size() >= 0 ? f : null;
  }

  /** A relative path that stays inside the snapshot folder (b11960 {@code is_valid_subpath}). */
  private static boolean isSafePath(String path) {
    if (path.isEmpty() || path.startsWith("/") || path.contains("\\") || path.contains(":")) {
      return false;
    }
    for (String segment : path.split("/", -1)) {
      if (segment.isEmpty() || segment.equals(".") || segment.equals("..")) {
        return false;
      }
    }
    return true;
  }

  private static HttpClient client() {
    return HttpClient.newBuilder()
        .followRedirects(HttpClient.Redirect.NORMAL)
        .connectTimeout(CONNECT_TIMEOUT)
        .build();
  }

  private static String get(URI uri, Duration timeout) throws IOException {
    try {
      HttpResponse<String> resp =
          client()
              .send(
                  HttpRequest.newBuilder(uri).timeout(timeout).GET().build(),
                  HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
      if (resp.statusCode() != 200) {
        throw new IOException("HTTP " + resp.statusCode());
      }
      return resp.body();
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new IOException("interrupted", e);
    }
  }

  private static String reason(Exception e) {
    String m = e.getMessage();
    return m == null || m.isBlank() ? e.getClass().getSimpleName() : m;
  }
}
