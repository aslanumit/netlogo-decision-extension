package decision;

import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Deletes one model from the Hugging Face cache, which other programs use too. Only files that
 * nothing else in the cache refers to are removed:
 *
 * <ul>
 *   <li>the model's entries in all snapshots of its repo, so earlier versions go as well;
 *   <li>their files in {@code blobs/}, unless another entry of the repo points to them;
 *   <li>content that huggingface_hub (2.x) keeps in the store shared by all repos ({@code
 *       <cache>/blobs/<2 digits>/<hash>}), by its own rule ({@code _shared_blobs.py}, {@code
 *       sweep_shared_blob}): only if its {@code .refs} list can be read and no blob in it still
 *       links there. If in doubt the content stays; {@code hf cache prune} removes it.
 * </ul>
 */
final class ModelDeleter {
  private static final Pattern HASH = Pattern.compile("[0-9a-f]{64}");
  private static final String STORE_MARKER = ".huggingface-shared-blobs";
  private static final String STORE_VERSION = "1\n";

  private ModelDeleter() {}

  /** Deletes the files {@code paths} (as in a snapshot) of the repo folder {@code repo}. */
  static void delete(Path cacheDir, Path repo, List<String> paths) throws IOException {
    Path snapshots = repo.resolve("snapshots");
    Set<Path> blobs = new HashSet<>();
    for (Path snapshot : folders(snapshots)) {
      for (String path : paths) {
        Path entry = snapshot.resolve(path);
        Path blob = blobOf(repo, entry);
        if (blob != null) {
          blobs.add(blob);
        }
        if (Files.isSymbolicLink(entry) || Files.isRegularFile(entry, LinkOption.NOFOLLOW_LINKS)) {
          Files.delete(entry);
        }
      }
    }
    for (Path entry : files(snapshots)) {
      blobs.remove(blobOf(repo, entry));
    }
    for (Path blob : blobs) {
      Path shared = sharedContent(cacheDir, blob);
      Files.deleteIfExists(blob);
      if (shared != null) {
        sweep(cacheDir, shared);
      }
    }
    removeEmptyFolders(snapshots);
    if (!Files.exists(snapshots)) {
      removeUnusedRepo(repo);
    }
  }

  /** The file in the repo's {@code blobs/} that a snapshot entry links to, or null. */
  private static Path blobOf(Path repo, Path entry) throws IOException {
    if (!Files.isSymbolicLink(entry)) {
      return null;
    }
    Path target = entry.getParent().resolve(Files.readSymbolicLink(entry)).normalize();
    return target.getParent().equals(repo.resolve("blobs").normalize()) ? target : null;
  }

  /** The content in the shared store that a repo's blob links to, or null. */
  private static Path sharedContent(Path cacheDir, Path blob) throws IOException {
    if (!Files.isSymbolicLink(blob)) {
      return null;
    }
    Path target = blob.getParent().resolve(Files.readSymbolicLink(blob)).normalize();
    String hash = target.getFileName().toString();
    boolean inStore =
        HASH.matcher(hash).matches()
            && target.equals(store(cacheDir).resolve(hash.substring(0, 2)).resolve(hash));
    return inStore ? target : null;
  }

  private static Path store(Path cacheDir) {
    return cacheDir.resolve("blobs").normalize();
  }

  /** Deletes shared content that no blob links to any more; keeps it if that is not certain. */
  private static void sweep(Path cacheDir, Path content) {
    Path refs = content.resolveSibling(content.getFileName() + ".refs");
    Path lockFile = content.resolveSibling(content.getFileName() + ".lock");
    try {
      Path marker = store(cacheDir).resolve(STORE_MARKER);
      if (!Files.isRegularFile(marker, LinkOption.NOFOLLOW_LINKS)
          || !Files.readString(marker).equals(STORE_VERSION)
          || !Files.isRegularFile(refs, LinkOption.NOFOLLOW_LINKS)
          || !Files.isRegularFile(lockFile, LinkOption.NOFOLLOW_LINKS)
          || !Files.isRegularFile(content, LinkOption.NOFOLLOW_LINKS)) {
        return;
      }
      try (FileChannel channel = FileChannel.open(lockFile, StandardOpenOption.WRITE);
          FileLock lock = channel.tryLock()) {
        if (lock == null) {
          return;
        }
        for (String line : Files.readAllLines(refs, StandardCharsets.UTF_8)) {
          Path blob = cacheDir.resolve(line).normalize();
          if (!line.isEmpty() && content.equals(sharedContent(cacheDir, blob))) {
            return;
          }
        }
        Files.delete(content);
        Files.deleteIfExists(refs);
      }
    } catch (IOException | RuntimeException e) {
      // the content stays, as huggingface_hub does
    }
  }

  /** Removes a repo folder without snapshots; files it does not know (such as downloads) stay. */
  private static void removeUnusedRepo(Path repo) throws IOException {
    Path refs = repo.resolve("refs");
    for (Path ref : files(refs)) {
      Files.delete(ref);
    }
    removeEmptyFolders(repo);
  }

  private static List<Path> folders(Path dir) throws IOException {
    List<Path> out = new ArrayList<>();
    if (Files.isDirectory(dir, LinkOption.NOFOLLOW_LINKS)) {
      try (DirectoryStream<Path> entries = Files.newDirectoryStream(dir)) {
        for (Path p : entries) {
          if (Files.isDirectory(p, LinkOption.NOFOLLOW_LINKS)) {
            out.add(p);
          }
        }
      }
    }
    return out;
  }

  /** The files and links below {@code dir}; links are not followed. */
  private static List<Path> files(Path dir) throws IOException {
    if (!Files.isDirectory(dir, LinkOption.NOFOLLOW_LINKS)) {
      return List.of();
    }
    try (Stream<Path> walk = Files.walk(dir)) {
      return walk.filter(p -> !Files.isDirectory(p, LinkOption.NOFOLLOW_LINKS)).toList();
    }
  }

  /** Removes {@code dir} and the folders in it that hold no files. */
  private static void removeEmptyFolders(Path dir) throws IOException {
    for (Path child : folders(dir)) {
      removeEmptyFolders(child);
    }
    try (Stream<Path> entries = Files.list(dir)) {
      if (entries.findAny().isPresent()) {
        return;
      }
    }
    Files.delete(dir);
  }
}
