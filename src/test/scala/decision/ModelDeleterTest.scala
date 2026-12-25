package decision

import java.io.IOException
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.nio.file.Path
import org.scalatest.funsuite.AnyFunSuite
import scala.jdk.CollectionConverters.*

/** Deleting one model from a made-up Hugging Face cache. */
class ModelDeleterTest extends AnyFunSuite:
  private val C1 = "1" * 40
  private val C2 = "2" * 40
  private val Content = "ab" + "0" * 62

  private def newCache(): Path = Files.createTempDirectory("hf cache")
  private def folder(cache: Path, repo: String): Path = cache.resolve("models--" + repo.replace("/", "--"))
  private def there(p: Path): Boolean = Files.exists(p, NOFOLLOW_LINKS)

  /** One entry snapshots/<commit>/<path> linking to blobs/<blob>, which is written if missing. */
  private def add(cache: Path, repo: String, commit: String, path: String, blob: String): Path =
    val dir = folder(cache, repo)
    val file = dir.resolve("blobs").resolve(blob)
    val entry = dir.resolve("snapshots").resolve(commit).resolve(path)
    Files.createDirectories(file.getParent)
    Files.createDirectories(entry.getParent)
    if !there(file) then Files.write(file, new Array[Byte](10))
    Files.createSymbolicLink(entry, entry.getParent.relativize(file))
    Files.createDirectories(dir.resolve("refs"))
    Files.writeString(dir.resolve("refs").resolve("main"), commit)
    entry

  /** huggingface_hub's store of shared content, with one file that the given blobs link to. */
  private def share(cache: Path, blobs: Path*): Path =
    val store = cache.resolve("blobs")
    val content = store.resolve("ab").resolve(Content)
    Files.createDirectories(content.getParent)
    Files.writeString(store.resolve(".huggingface-shared-blobs"), "1\n")
    Files.write(content, new Array[Byte](10))
    Files.createFile(content.resolveSibling(Content + ".lock"))
    Files.writeString(
      content.resolveSibling(Content + ".refs"),
      blobs.map(b => cache.relativize(b).toString.replace('\\', '/') + "\n").mkString
    )
    for b <- blobs do
      Files.deleteIfExists(b)
      Files.createSymbolicLink(b, b.getParent.relativize(content))
    content

  private def names(cache: Path): List[String] = ModelCache.scan(cache).asScala.map(_.name).toList

  private def delete(cache: Path, name: String, running: String*): Unit =
    ModelCache.delete(cache, java.util.Map.of(), name, running.asJava)

  test("the only model of a repo goes with its folder; other repos stay"):
    val cache = newCache()
    add(cache, "o/A-GGUF", C1, "A-Q8_0.gguf", "aaa")
    val other = add(cache, "o/B-GGUF", C1, "B-Q8_0.gguf", "bbb")
    delete(cache, "o/A-GGUF:Q8_0")
    assert(!there(folder(cache, "o/A-GGUF")))
    assert(names(cache) == List("o/B-GGUF:Q8_0") && Files.size(other) == 10)

  test("only the chosen quant goes, with its earlier versions"):
    val cache = newCache()
    add(cache, "o/A-GGUF", C1, "A-Q8_0.gguf", "old")
    add(cache, "o/A-GGUF", C2, "A-Q8_0.gguf", "new")
    add(cache, "o/A-GGUF", C2, "A-BF16.gguf", "bf")
    add(cache, "o/A-GGUF", C2, "README.md", "readme")
    delete(cache, "o/A-GGUF:Q8_0")
    val blobs = folder(cache, "o/A-GGUF").resolve("blobs")
    assert(names(cache) == List("o/A-GGUF:BF16"))
    assert(Files.list(blobs).toList.asScala.map(_.getFileName.toString).toSet == Set("bf", "readme"))
    assert(!there(folder(cache, "o/A-GGUF").resolve("snapshots").resolve(C1)))

  test("all parts of a split model go"):
    val cache = newCache()
    add(cache, "o/S-GGUF", C1, "S-Q8_0-00001-of-00002.gguf", "p1")
    add(cache, "o/S-GGUF", C1, "S-Q8_0-00002-of-00002.gguf", "p2")
    delete(cache, "o/S-GGUF:Q8_0")
    assert(!there(folder(cache, "o/S-GGUF")))

  test("a file that another entry of the repo uses stays"):
    val cache = newCache()
    add(cache, "o/A-GGUF", C1, "A-Q8_0.gguf", "same")
    val copy = add(cache, "o/A-GGUF", C1, "copy/other.bin", "same")
    delete(cache, "o/A-GGUF:Q8_0")
    assert(Files.size(copy) == 10)

  test("a model without links (Windows) is deleted from the snapshot"):
    val cache = newCache()
    val entry = add(cache, "o/A-GGUF", C1, "A-Q8_0.gguf", "aaa")
    Files.delete(entry)
    Files.move(folder(cache, "o/A-GGUF").resolve("blobs").resolve("aaa"), entry)
    delete(cache, "o/A-GGUF:Q8_0")
    assert(!there(folder(cache, "o/A-GGUF")))

  test("unfinished downloads of the repo stay"):
    val cache = newCache()
    add(cache, "o/A-GGUF", C1, "A-Q8_0.gguf", "aaa")
    val part = folder(cache, "o/A-GGUF").resolve("blobs").resolve("zzz.incomplete")
    Files.write(part, new Array[Byte](3))
    delete(cache, "o/A-GGUF:Q8_0")
    assert(there(part) && names(cache) == Nil)

  test("shared content goes only with its last user"):
    val cache = newCache()
    add(cache, "o/A-GGUF", C1, "A-Q8_0.gguf", "aaa")
    val other = add(cache, "o/B", C1, "B-Q8_0.gguf", "bbb")
    val content = share(
      cache,
      folder(cache, "o/A-GGUF").resolve("blobs").resolve("aaa"),
      folder(cache, "o/B").resolve("blobs").resolve("bbb")
    )
    delete(cache, "o/A-GGUF:Q8_0")
    assert(there(content) && Files.size(other) == 10)
    delete(cache, "o/B:Q8_0")
    assert(!there(content) && !there(content.resolveSibling(Content + ".refs")))

  test("shared content stays when its list of users is missing or the store is of another version"):
    for spoil <- List[Path => Unit](
        c => Files.delete(c.resolveSibling(Content + ".refs")),
        c => Files.writeString(c.getParent.getParent.resolve(".huggingface-shared-blobs"), "2\n")
      )
    do
      val cache = newCache()
      add(cache, "o/A-GGUF", C1, "A-Q8_0.gguf", "aaa")
      val content = share(cache, folder(cache, "o/A-GGUF").resolve("blobs").resolve("aaa"))
      spoil(content)
      delete(cache, "o/A-GGUF:Q8_0")
      assert(there(content) && names(cache) == Nil)

  test("a link that leads out of the cache is removed, its target is not"):
    val cache = newCache()
    val outside = Files.write(Files.createTempDirectory("own files").resolve("mine.gguf"), new Array[Byte](5))
    val entry = add(cache, "o/A-GGUF", C1, "A-Q8_0.gguf", "aaa")
    Files.delete(entry)
    Files.createSymbolicLink(entry, outside)
    delete(cache, "o/A-GGUF:Q8_0")
    assert(!there(entry) && there(outside))

  test("a loaded model is not deleted"):
    val cache = newCache()
    val entry = add(cache, "o/A-GGUF", C1, "A-Q8_0.gguf", "aaa")
    for args <- List(List("-hf", "o/A-GGUF:Q8_0"), List("-m", entry.toString)) do
      val key = ModelArgs.registryKey(args.asJava, Path.of("/bin/llama-server"))
      val e = intercept[IOException](delete(cache, "o/A-GGUF:Q8_0", key))
      assert(e.getMessage.startsWith("decision: this model is loaded."))
    assert(names(cache) == List("o/A-GGUF:Q8_0"))
    delete(cache, "o/A-GGUF:Q8_0", "-hf o/Other-GGUF @ /bin/llama-server")
    assert(names(cache) == Nil)
