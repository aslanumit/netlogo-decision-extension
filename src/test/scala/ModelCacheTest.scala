import decision.ModelCache
import decision.ModelCache.Model
import java.nio.file.Files
import java.nio.file.Path
import org.scalatest.funsuite.AnyFunSuite
import scala.jdk.CollectionConverters.*

class ModelCacheTest extends AnyFunSuite:
  private val C1 = "1" * 40
  private val C2 = "2" * 40
  private val home = Path.of("/home/q")

  private def newCache(): Path = Files.createTempDirectory("hf cache")

  private def folder(cache: Path, id: String): Path =
    cache.resolve("models--" + id.replace("/", "--"))

  /** Writes refs/<name> = commit and snapshots/<commit>/<path> filled with zero bytes. */
  private def repoAt(dir: Path, ref: (String, String), files: (String, Int)*): Path =
    val (refName, commit) = ref
    Files.createDirectories(dir.resolve("refs"))
    Files.writeString(dir.resolve("refs").resolve(refName), commit)
    val snap = dir.resolve("snapshots").resolve(commit)
    Files.createDirectories(snap)
    for (p, n) <- files do
      val f = snap.resolve(p)
      Files.createDirectories(f.getParent)
      Files.write(f, new Array[Byte](n))
    snap

  private def repo(cache: Path, id: String, ref: (String, String), files: (String, Int)*): Path =
    repoAt(folder(cache, id), ref, files*)

  private def scan(cache: Path): List[Model] = ModelCache.scan(cache).asScala.toList

  private def names(cache: Path): List[String] = scan(cache).map(_.name)

  private def dir(env: Map[String, String], windows: Boolean = false): Path =
    ModelCache.cacheDir(env.asJava, windows, home)

  test("cache dir follows llama.cpp's env var order"):
    assert(dir(Map("LLAMA_CACHE" -> "/a", "HF_HUB_CACHE" -> "/b")) == Path.of("/a"))
    assert(dir(Map("HF_HUB_CACHE" -> "/b", "HF_HOME" -> "/c")) == Path.of("/b"))
    assert(dir(Map("HUGGINGFACE_HUB_CACHE" -> "/d", "HF_HOME" -> "/c")) == Path.of("/d"))
    assert(dir(Map("HF_HOME" -> "/c", "XDG_CACHE_HOME" -> "/x")) == Path.of("/c/hub"))
    assert(dir(Map("XDG_CACHE_HOME" -> "/x", "HOME" -> "/h")) == Path.of("/x/huggingface/hub"))
    assert(dir(Map("HOME" -> "/h")) == Path.of("/h/.cache/huggingface/hub"))
    assert(
      dir(Map("HOME" -> "/h", "USERPROFILE" -> "/u"), windows = true) ==
        Path.of("/u/.cache/huggingface/hub")
    )
    assert(dir(Map()) == Path.of("/home/q/.cache/huggingface/hub"))

  test("empty env values count as unset"):
    assert(dir(Map("LLAMA_CACHE" -> "", "HF_HOME" -> "/c")) == Path.of("/c/hub"))

  test("lists a tagged GGUF as repo:TAG with its size"):
    val cache = newCache()
    repo(cache, "ggml-org/Laya-GGUF", "main" -> C1, "Laya-BF16.gguf" -> 805)
    assert(
      scan(cache) == List(Model("ggml-org/Laya-GGUF:BF16", 805L, "ggml-org/Laya-GGUF:BF16"))
    )

  test("uses only the snapshot refs/main points to"):
    val cache = newCache()
    repo(cache, "o/q", "main" -> C1, "Q-BF16.gguf" -> 10)
    repo(cache, "o/q", "main" -> C2, "Q-BF16.gguf" -> 20)
    assert(scan(cache) == List(Model("o/q:BF16", 20L, "o/q:BF16")))

  test(
    "falls back to another ref when there is no refs/main, and skips repos without a valid ref or snapshot"
  ):
    val cache = newCache()
    repo(cache, "o/dev", "dev" -> C1, "X-Q8_0.gguf" -> 5)
    repo(cache, "o/bad", "main" -> "not-a-commit", "X-Q8_0.gguf" -> 5)
    val gone = folder(cache, "o/gone")
    repoAt(gone, "other" -> C2, "X-Q8_0.gguf" -> 5)
    Files.delete(gone.resolve("refs").resolve("other"))
    Files.writeString(gone.resolve("refs").resolve("main"), C1)
    assert(names(cache) == List("o/dev:Q8_0"))

  test("skips non-GGUF repos, sidecars and imatrix files"):
    val cache = newCache()
    repo(cache, "o/st", "main" -> C1, "model.safetensors" -> 5)
    repo(
      cache,
      "o/m",
      "main" -> C1,
      "mmproj-X-F16.gguf" -> 1,
      "X-imatrix.gguf" -> 1,
      "mtp-X-Q8_0.gguf" -> 1,
      "X-Q4_K_M.gguf" -> 1
    )
    assert(names(cache) == List("o/m:Q4_K_M"))

  test("skips folders that are not valid model repo ids"):
    val cache = newCache()
    repoAt(cache.resolve("datasets--a--b"), "main" -> C1, "X-Q8_0.gguf" -> 1)
    repoAt(cache.resolve("models--a--b--c"), "main" -> C1, "X-Q8_0.gguf" -> 1)
    repoAt(cache.resolve("models--only"), "main" -> C1, "X-Q8_0.gguf" -> 1)
    assert(scan(cache) == Nil)

  test("a split model is one row with the summed size"):
    val cache = newCache()
    repo(
      cache,
      "o/s",
      "main" -> C1,
      "X-Q8_0-00001-of-00002.gguf" -> 10,
      "X-Q8_0-00002-of-00002.gguf" -> 20
    )
    assert(scan(cache) == List(Model("o/s:Q8_0", 30L, "o/s:Q8_0")))

  test("a split model with a missing part is not listed"):
    val cache = newCache()
    repo(cache, "o/s", "main" -> C1, "X-Q8_0-00001-of-00002.gguf" -> 10)
    assert(scan(cache) == Nil)

  test("F16 next to BF16: the F16 row copies a path, the BF16 row keeps its tag"):
    val cache = newCache()
    val snap = repo(cache, "o/r", "main" -> C1, "X-F16.gguf" -> 1, "X-BF16.gguf" -> 2)
    val f16 = ModelCache.netLogoPathText(snap.resolve("X-F16.gguf").toAbsolutePath.toString)
    assert(
      scan(cache).toSet ==
        Set(Model("o/r:BF16", 2L, "o/r:BF16"), Model("o/r/X-F16.gguf", 1L, f16))
    )

  test("a name suffix that is not a quant copies its absolute path"):
    val cache = newCache()
    val snap = repo(cache, "o/r", "main" -> C1, "Llama-3.2-1B.gguf" -> 3)
    val path = ModelCache.netLogoPathText(snap.resolve("Llama-3.2-1B.gguf").toAbsolutePath.toString)
    assert(scan(cache) == List(Model("o/r/Llama-3.2-1B.gguf", 3L, path)))

  test("F16 alone copies its absolute path, since online F16 also matches BF16 files"):
    val cache = newCache()
    val snap = repo(cache, "o/r", "main" -> C1, "X-F16.gguf" -> 1)
    val path = ModelCache.netLogoPathText(snap.resolve("X-F16.gguf").toAbsolutePath.toString)
    assert(scan(cache) == List(Model("o/r/X-F16.gguf", 1L, path)))

  test("common quant tags keep the repo:TAG name"):
    val cache = newCache()
    val tags = List("Q4_K_M", "Q8_0", "IQ4_XS", "TQ1_0", "MXFP4", "F32", "Q4_K_XL")
    for t <- tags do repo(cache, "o/" + t, "main" -> C1, "X-" + t + ".gguf" -> 1)
    assert(scan(cache).forall(m => m.copyText == m.name))
    assert(names(cache).map(_.split(':')(1)).toSet == tags.toSet)

  test("a file without a tag copies its absolute path"):
    val cache = newCache()
    val snap = repo(cache, "o/r", "main" -> C1, "model.gguf" -> 3)
    val path = ModelCache.netLogoPathText(snap.resolve("model.gguf").toAbsolutePath.toString)
    assert(scan(cache) == List(Model("o/r/model.gguf", 3L, path)))

  test("follows symlinks for size and skips a broken symlink"):
    val cache = newCache()
    val snap = repo(cache, "o/l", "main" -> C1)
    val blobs = Files.createDirectories(folder(cache, "o/l").resolve("blobs"))
    Files.write(blobs.resolve("abc"), new Array[Byte](100))
    Files.createSymbolicLink(snap.resolve("X-Q8_0.gguf"), Path.of("../../blobs/abc"))
    Files.createSymbolicLink(snap.resolve("Y-Q4_0.gguf"), Path.of("../../blobs/missing"))
    assert(scan(cache) == List(Model("o/l:Q8_0", 100L, "o/l:Q8_0")))

  test("rows are sorted by name, case-insensitive"):
    val cache = newCache()
    for id <- List("b/Z-GGUF", "a/y-GGUF", "A/x-GGUF") do
      repo(cache, id, "main" -> C1, "M-Q8_0.gguf" -> 1)
    assert(names(cache) == List("A/x-GGUF:Q8_0", "a/y-GGUF:Q8_0", "b/Z-GGUF:Q8_0"))

  test("a missing cache folder gives no rows"):
    assert(scan(newCache().resolve("missing")) == Nil)

  test("formatSize uses decimal units"):
    assert(ModelCache.formatSize(0L) == "0 B")
    assert(ModelCache.formatSize(999L) == "999 B")
    assert(ModelCache.formatSize(1000L) == "1.0 KB")
    assert(ModelCache.formatSize(804000000L) == "804 MB")
    assert(ModelCache.formatSize(1500000000L) == "1.5 GB")
    assert(ModelCache.formatSize(12400000000L) == "12 GB")

  test("netLogoPathText turns backslashes into slashes"):
    assert(ModelCache.netLogoPathText("C:\\Users\\a b\\x.gguf") == "C:/Users/a b/x.gguf")
    assert(ModelCache.netLogoPathText("/u/x.gguf") == "/u/x.gguf")
