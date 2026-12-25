package decision;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.Enumeration;
import java.util.Locale;
import java.util.Optional;
import java.util.stream.Stream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/** Downloads, verifies and unpacks the pinned llama.cpp release into a per-user cache. */
public final class ServerInstaller {
  /** Pinned llama.cpp release tag. */
  static final String RELEASE = "b11960";

  public static final URI DEFAULT_BASE_URL =
      URI.create("https://github.com/ggml-org/llama.cpp/releases/download/" + RELEASE + "/");

  /** A release archive and its expected SHA-256 (lowercase hex). */
  public record Asset(String name, String sha256) {}

  private ServerInstaller() {}

  public static Asset assetFor(String osName, String osArch) {
    String os = osName.toLowerCase(Locale.ROOT);
    String arch = osArch.toLowerCase(Locale.ROOT);
    boolean x64 = arch.equals("amd64") || arch.equals("x86_64");
    if (os.contains("mac") && arch.equals("aarch64")) {
      return new Asset(
          "llama-b11960-bin-macos-arm64.tar.gz",
          "58e5a5e1d7c2bf66cedd9c29e0323f3e570660a70a1e2156d32eed08f4cc1e3c");
    }
    if (os.contains("mac") && x64) {
      return new Asset(
          "llama-b11960-bin-macos-x64.tar.gz",
          "d1e6c9ddcaed9a3b1bb8f3d946bdb3481c7b919357a4029dcb747762397f1da5");
    }
    if (os.contains("linux") && x64) {
      return new Asset(
          "llama-b11960-bin-ubuntu-x64.tar.gz",
          "31cc3a6bc638ac6c48dc4b1b74888f1eaadf3d14227c1e5f67daf9a49541d97a");
    }
    if (os.contains("windows") && arch.equals("amd64")) {
      return new Asset(
          "llama-b11960-bin-win-cpu-x64.zip",
          "73f962f82850d244db47eaacb9d913637027b82399124324298576d58c5f4287");
    }
    throw new UnsupportedOperationException(
        "decision: unsupported platform "
            + osName
            + "/"
            + osArch
            + "; use decision:set-server-path.");
  }

  /** Returns the llama-server binary, downloading and unpacking the asset if not yet cached. */
  public static Path ensureInstalled(Path cacheRoot, URI baseUrl, Asset asset) throws IOException {
    try {
      return install(cacheRoot, baseUrl, asset);
    } catch (UncheckedIOException e) {
      throw new IOException(
          "decision: cannot install " + asset.name() + ": " + e.getCause(), e.getCause());
    } catch (IOException e) {
      if (e.getMessage() != null && e.getMessage().startsWith("decision: ")) {
        throw e;
      }
      throw new IOException("decision: cannot install " + asset.name() + ": " + e, e);
    }
  }

  /**
   * True if the asset is already unpacked in the cache, so {@code ensureInstalled} won't download.
   */
  public static boolean isInstalled(Path cacheRoot, Asset asset) {
    return Files.isDirectory(installDir(cacheRoot, asset));
  }

  private static Path installDir(Path cacheRoot, Asset asset) {
    return cacheRoot.resolve("llama.cpp").resolve(RELEASE).resolve(dirName(asset.name()));
  }

  private static Path install(Path cacheRoot, URI baseUrl, Asset asset) throws IOException {
    Path finalDir = installDir(cacheRoot, asset);
    if (Files.isDirectory(finalDir)) {
      return binaryIn(finalDir, asset);
    }
    Files.createDirectories(cacheRoot);
    Path archive = Files.createTempFile(cacheRoot, ".download-", ".tmp");
    Path work = null;
    try {
      download(baseUrl.resolve(asset.name()), archive, asset);
      work = Files.createTempDirectory(cacheRoot, ".unpack-");
      extract(archive, work, asset);
      binaryIn(work, asset); // fail before publishing if the archive has no server binary
      Files.createDirectories(finalDir.getParent());
      try {
        move(work, finalDir);
      } catch (IOException e) {
        if (!Files.isDirectory(finalDir)) {
          throw new IOException("decision: cannot install " + asset.name() + ": " + e, e);
        }
        // another workspace won the race; use its install
      }
      return binaryIn(finalDir, asset);
    } finally {
      Files.deleteIfExists(archive);
      if (work != null) {
        deleteRecursively(work);
      }
    }
  }

  private static String dirName(String assetName) {
    if (assetName.endsWith(".tar.gz")) {
      return assetName.substring(0, assetName.length() - ".tar.gz".length());
    }
    if (assetName.endsWith(".zip")) {
      return assetName.substring(0, assetName.length() - ".zip".length());
    }
    return assetName;
  }

  private static void move(Path from, Path to) throws IOException {
    try {
      Files.move(from, to, StandardCopyOption.ATOMIC_MOVE);
    } catch (AtomicMoveNotSupportedException e) {
      throw new IOException(e);
    }
  }

  private static void download(URI url, Path target, Asset asset) throws IOException {
    HttpClient http =
        HttpClient.newBuilder()
            .followRedirects(HttpClient.Redirect.NORMAL)
            .connectTimeout(Duration.ofSeconds(15))
            .build();
    HttpRequest req = HttpRequest.newBuilder(url).GET().build();
    MessageDigest digest;
    try {
      digest = MessageDigest.getInstance("SHA-256");
    } catch (NoSuchAlgorithmException e) {
      throw new IOException("decision: SHA-256 unavailable: " + e, e);
    }
    try {
      HttpResponse<InputStream> resp = http.send(req, HttpResponse.BodyHandlers.ofInputStream());
      try (InputStream body = resp.body()) {
        if (resp.statusCode() != 200) {
          throw new IOException(
              "decision: download of " + asset.name() + " failed with HTTP " + resp.statusCode());
        }
        try (DigestInputStream in = new DigestInputStream(body, digest);
            OutputStream out = Files.newOutputStream(target)) {
          in.transferTo(out);
        }
      }
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new IOException("decision: download of " + asset.name() + " interrupted", e);
    } catch (IOException e) {
      if (e.getMessage() != null && e.getMessage().startsWith("decision: ")) {
        throw e;
      }
      throw new IOException("decision: download of " + asset.name() + " failed: " + e, e);
    }
    String actual = hex(digest.digest());
    if (!actual.equalsIgnoreCase(asset.sha256())) {
      throw new IOException("decision: checksum mismatch for " + asset.name() + ".");
    }
  }

  private static String hex(byte[] bytes) {
    StringBuilder sb = new StringBuilder();
    for (byte b : bytes) {
      sb.append(String.format("%02x", b & 0xff));
    }
    return sb.toString();
  }

  private static void extract(Path archive, Path dir, Asset asset) throws IOException {
    if (asset.name().endsWith(".zip")) {
      unzip(archive, dir);
      return;
    }
    Process p;
    try {
      p =
          new ProcessBuilder("tar", "-xzf", archive.toString(), "-C", dir.toString())
              .redirectErrorStream(true)
              .start();
    } catch (IOException e) {
      throw new IOException(
          "decision: tar not found; use decision:set-server-path. (" + e + ")", e);
    }
    String output = new String(p.getInputStream().readAllBytes());
    try {
      if (p.waitFor() != 0) {
        throw new IOException(
            "decision: could not unpack " + asset.name() + " (tar failed): " + output.strip());
      }
    } catch (InterruptedException e) {
      p.destroy();
      Thread.currentThread().interrupt();
      throw new IOException("decision: unpacking " + asset.name() + " interrupted", e);
    }
  }

  private static void unzip(Path archive, Path dir) throws IOException {
    Path root = dir.toAbsolutePath().normalize();
    try (ZipFile zip = new ZipFile(archive.toFile())) {
      Enumeration<? extends ZipEntry> entries = zip.entries();
      while (entries.hasMoreElements()) {
        ZipEntry entry = entries.nextElement();
        Path target = root.resolve(entry.getName()).normalize();
        if (!target.startsWith(root)) {
          throw new IOException("decision: unsafe path in archive: " + entry.getName());
        }
        if (entry.isDirectory()) {
          Files.createDirectories(target);
        } else {
          Files.createDirectories(target.getParent());
          try (InputStream in = zip.getInputStream(entry)) {
            Files.copy(in, target);
          }
        }
      }
    }
  }

  private static Path binaryIn(Path dir, Asset asset) throws IOException {
    Optional<Path> found;
    try (Stream<Path> files = Files.walk(dir, 2)) {
      found =
          files
              .filter(p -> {
                String n = p.getFileName().toString();
                return (n.equals("llama-server") || n.equals("llama-server.exe"))
                    && !Files.isDirectory(p, LinkOption.NOFOLLOW_LINKS);
              })
              .findFirst();
    }
    Path bin =
        found.orElseThrow(
            () -> new IOException("decision: no llama-server binary found in " + asset.name()));
    if (!bin.toFile().setExecutable(true, false) && !Files.isExecutable(bin)) {
      throw new IOException("decision: cannot make " + bin + " executable");
    }
    return bin;
  }

  private static void deleteRecursively(Path p) throws IOException {
    if (Files.isDirectory(p, LinkOption.NOFOLLOW_LINKS)) {
      try (Stream<Path> children = Files.list(p)) {
        for (Path c : (Iterable<Path>) children::iterator) {
          deleteRecursively(c);
        }
      }
    }
    Files.deleteIfExists(p);
  }
}
