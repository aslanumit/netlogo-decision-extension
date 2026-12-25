import com.eclipsesource.json.JsonArray
import com.eclipsesource.json.JsonObject
import com.sun.net.httpserver.HttpServer
import decision.ModelHub
import java.io.IOException
import java.net.InetSocketAddress
import java.net.URI
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import java.util.HexFormat
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import org.scalatest.funsuite.AnyFunSuite
import scala.jdk.CollectionConverters.*

class ModelHubTest extends AnyFunSuite:
  private val C1 = "a" * 40
  private val C2 = "b" * 40

  private def sha256(b: Array[Byte]): String =
    HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b))

  /** n bytes whose content depends on n and seed, so equal sizes can still differ. */
  private def bytes(n: Int, seed: Int = 0): Array[Byte] = Array.tabulate(n)(i => (i * 31 + n + seed).toByte)

  /** A fake huggingface.co: responses by path (query ignored), request counts by path. */
  private class Hub:
    val responses = ConcurrentHashMap[String, (Int, Array[Byte], Map[String, String])]()
    private val hits = ConcurrentHashMap[String, AtomicInteger]()
    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
    server.createContext(
      "/",
      ex =>
        val path = ex.getRequestURI.getRawPath
        hits.computeIfAbsent(path, _ => AtomicInteger()).incrementAndGet()
        val (status, body, headers) =
          Option(responses.get(path)).getOrElse((404, "not found".getBytes(StandardCharsets.UTF_8), Map()))
        headers.foreach((k, v) => ex.getResponseHeaders.add(k, v))
        ex.sendResponseHeaders(status, if body.isEmpty then -1 else body.length.toLong)
        if body.nonEmpty then ex.getResponseBody.write(body)
        ex.close()
    )
    server.start()
    def base: URI = URI.create("http://127.0.0.1:" + server.getAddress.getPort + "/")
    def stop(): Unit = server.stop(0)
    def json(path: String, body: String): Unit =
      responses.put(path, (200, body.getBytes(StandardCharsets.UTF_8), Map()))
    def hitsOf(path: String): Int = Option(hits.get(path)).map(_.get).getOrElse(0)

  private def withHub[T](body: Hub => T): T =
    val hub = Hub()
    try body(hub)
    finally hub.stop()

  private type Repo = (String, String, Seq[(String, Array[Byte])])

  /** The repos of each fake site, for `rows`. */
  private val published = ConcurrentHashMap[Hub, Seq[Repo]]()

  /** Serves the repos' information and one tree per repo; files are in tree order; .gguf files are LFS. */
  private def publish(hub: Hub, repos: Repo*): Unit =
    published.put(hub, repos)
    for (id, sha, files) <- repos do
      hub.json("/api/models/" + id, JsonObject().add("id", id).add("sha", sha).toString)
      val tree = JsonArray()
      for (p, b) <- files do
        val o = JsonObject().add("type", "file").add("path", p).add("size", b.length).add("oid", "0" * 40)
        if p.endsWith(".gguf") then o.add("lfs", JsonObject().add("oid", sha256(b)).add("size", b.length))
        tree.add(o)
      hub.json("/api/models/" + id + "/tree/" + sha, tree.toString)

  /** The models of all published repos, by name. */
  private def rows(hub: Hub): List[ModelHub.Remote] =
    published.get(hub).toList.flatMap((id, sha, _) => ModelHub.listRepo(hub.base, id, sha).asScala).sortBy(_.name)

  private def curated(repo: String, tag: String) = ModelHub.Curated("T", "M", "A", repo, tag, 1L, java.util.List.of())

  test("lists the GGUF model files of a repo"):
    withHub { hub =>
      publish(
        hub,
        (
          "o/A-GGUF",
          C2,
          Seq(
            "A-Q8_0.gguf" -> bytes(8),
            "A-BF16.gguf" -> bytes(16),
            "mmproj-A-F16.gguf" -> bytes(4),
            "README.md" -> bytes(3)
          )
        )
      )
      val r = rows(hub)
      assert(r.map(_.name) == List("o/A-GGUF:BF16", "o/A-GGUF:Q8_0"))
      val q8 = r(1)
      assert(q8.bytes == 8L && q8.commit == C2 && q8.repo == "o/A-GGUF")
      assert(q8.parts.asScala.map(_.path) == List("A-Q8_0.gguf"))
      assert(q8.parts.get(0).oid == sha256(bytes(8)) && q8.parts.get(0).lfs)
    }

  test("a split model is one row with the summed size"):
    withHub { hub =>
      publish(
        hub,
        ("o/s", C1, Seq("X-Q8_0-00002-of-00002.gguf" -> bytes(20), "X-Q8_0-00001-of-00002.gguf" -> bytes(10)))
      )
      val r = rows(hub)
      assert(r.map(_.name) == List("o/s:Q8_0"))
      assert(r.head.bytes == 30L)
      assert(
        r.head.parts.asScala.map(_.path) ==
          List("X-Q8_0-00001-of-00002.gguf", "X-Q8_0-00002-of-00002.gguf")
      )
    }

  test("names fall back to the repo path when the tag does not pick exactly this file"):
    withHub { hub =>
      publish(
        hub,
        (
          "o/r",
          C1,
          Seq(
            "X-F16.gguf" -> bytes(1),
            "X-BF16.gguf" -> bytes(2),
            "X-Q8_0.gguf" -> bytes(3),
            "Y-Q8_0.gguf" -> bytes(4)
          )
        )
      )
      assert(
        rows(hub).map(_.name).toSet ==
          Set("o/r:BF16", "o/r/X-F16.gguf", "o/r:Q8_0", "o/r/Y-Q8_0.gguf")
      )
      assert(rows(hub).find(_.name == "o/r:Q8_0").get.parts.get(0).path == "X-Q8_0.gguf")
    }

  test("unsafe paths, oids and commits are skipped"):
    withHub { hub =>
      publish(
        hub,
        ("o/r", C1, Seq("../evil-Q8_0.gguf" -> bytes(1), "a//b-Q4_0.gguf" -> bytes(2), "ok-Q8_0.gguf" -> bytes(3))),
        ("o/bad", "not-a-commit", Seq("X-Q8_0.gguf" -> bytes(4)))
      )
      assert(rows(hub).map(_.name) == List("o/r:Q8_0"))
      assert(rows(hub).head.repoFiles.asScala.map(_.path) == List("ok-Q8_0.gguf"))
    }

  test("find gives the file of each recommended model and says why others are missing"):
    withHub { hub =>
      publish(
        hub,
        ("o/A-GGUF", C1, Seq("A-Q8_0.gguf" -> bytes(8), "A-BF16.gguf" -> bytes(16))),
        ("o/B-GGUF", C2, Seq("B-Q4_0.gguf" -> bytes(4)))
      )
      hub.json("/api/models/o/bad", "not json")
      val wanted = List(curated("o/A-GGUF", "BF16"), curated("o/B-GGUF", "BF16"), curated("o/gone", "BF16"), curated("o/bad", "BF16"))
      val listing = ModelHub.find(hub.base, wanted.asJava)
      assert(listing.found.asScala.view.mapValues(r => (r.commit, r.bytes)).toMap == Map("o/A-GGUF:BF16" -> (C1, 16L)))
      assert(listing.rows.asScala.map(_.name).toSet == Set("o/A-GGUF:Q8_0", "o/A-GGUF:BF16", "o/B-GGUF:Q4_0"))
      assert(listing.problems.keySet.asScala == Set("o/B-GGUF:BF16", "o/gone:BF16", "o/bad:BF16"))
      assert(listing.problems.get("o/B-GGUF:BF16") == "the repository has no BF16 file")
      assert(listing.problems.get("o/gone:BF16") == "HTTP 404")
    }

  test("find fails as a whole when the site cannot be reached"):
    val closed = Hub()
    val base = closed.base
    closed.stop()
    val e = intercept[IOException](ModelHub.find(base, List(curated("o/A-GGUF", "BF16")).asJava))
    assert(e.getMessage.startsWith("decision: cannot reach 127.0.0.1: "))

  test("status tells a missing, an outdated and a current model apart"):
    withHub { hub =>
      val files = Seq("A-BF16.gguf" -> bytes(8))
      publish(hub, ("o/A-GGUF", C1, files))
      serve(hub, "o/A-GGUF", C1, files)
      val model = curated("o/A-GGUF", "BF16")
      val cache = newCache()
      def status(remote: ModelHub.Remote) =
        ModelHub.status(cache, model, remote, decision.ModelCache.scan(cache))
      val first = rows(hub).head
      assert(status(first) == ModelHub.Status.MISSING && status(null) == ModelHub.Status.MISSING)
      assert(download(hub, cache, first)._1)
      assert(status(first) == ModelHub.Status.DOWNLOADED && status(null) == ModelHub.Status.DOWNLOADED)
      publish(hub, ("o/A-GGUF", C2, Seq("A-BF16.gguf" -> bytes(9))))
      assert(status(rows(hub).head) == ModelHub.Status.OUTDATED)
    }

  test("isDownloaded needs the snapshot entry at the current commit and refs/main"):
    withHub { hub =>
      publish(hub, ("o/A-GGUF", C2, Seq("A-Q8_0.gguf" -> bytes(8))))
      val model = rows(hub).head
      val cache = Files.createTempDirectory("hub cache")
      val dir = cache.resolve("models--o--A-GGUF")
      Files.createDirectories(dir.resolve("blobs"))
      Files.write(dir.resolve("blobs").resolve(model.parts.get(0).oid), bytes(8))
      assert(!ModelHub.isDownloaded(cache, model))
      Files.createDirectories(dir.resolve("refs"))
      Files.createDirectories(dir.resolve("snapshots").resolve(C1))
      Files.write(dir.resolve("snapshots").resolve(C1).resolve("A-Q8_0.gguf"), bytes(8))
      Files.writeString(dir.resolve("refs").resolve("main"), C1)
      assert(!ModelHub.isDownloaded(cache, model))
      Files.createDirectories(dir.resolve("snapshots").resolve(C2))
      Files.write(dir.resolve("snapshots").resolve(C2).resolve("A-Q8_0.gguf"), bytes(8))
      assert(!ModelHub.isDownloaded(cache, model))
      Files.writeString(dir.resolve("refs").resolve("main"), C2)
      assert(ModelHub.isDownloaded(cache, model))
    }

  // ---- download ----

  /** Serves each file as a 307 from /<repo>/resolve/<sha>/<path> to /cdn/<sha256>. */
  private def serve(hub: Hub, repo: String, sha: String, files: Seq[(String, Array[Byte])]): Unit =
    for (p, b) <- files do
      val oid = sha256(b)
      hub.responses.put(
        "/" + repo + "/resolve/" + sha + "/" + p,
        (307, Array.emptyByteArray, Map("Location" -> ("/cdn/" + oid)))
      )
      hub.responses.put("/cdn/" + oid, (200, b, Map()))

  private def newCache(): Path = Files.createTempDirectory("hub cache")

  private def repoDir(cache: Path, repo: String): Path =
    cache.resolve("models--" + repo.replace("/", "--"))

  private def blobFiles(dir: Path): List[String] =
    val blobs = dir.resolve("blobs")
    if !Files.isDirectory(blobs) then Nil
    else Files.list(blobs).iterator().asScala.map(_.getFileName.toString).toList.sorted

  private def download(
      hub: Hub,
      cache: Path,
      row: ModelHub.Remote,
      cancelAfter: Int = -1,
      linker: ModelHub.Linker = ModelHub.SYMLINK
  ): (Boolean, List[(Long, Long)]) =
    val calls = scala.collection.mutable.ListBuffer[(Long, Long)]()
    val done = ModelHub.download(
      hub.base,
      cache,
      row,
      (d, t) => calls += ((d, t)),
      () => cancelAfter >= 0 && calls.size > cancelAfter,
      linker
    )
    (done, calls.toList)

  private def scanNames(cache: Path): List[String] =
    decision.ModelCache.scan(cache).asScala.toList.map(_.name)

  test(
    "download writes the blob, a relative symlink and refs/main, follows the redirect, and ModelCache lists it under the same name"
  ):
    withHub { hub =>
      val files = Seq("A-Q8_0.gguf" -> bytes(8))
      publish(hub, ("o/A-GGUF", C2, files))
      serve(hub, "o/A-GGUF", C2, files)
      val cache = newCache()
      assert(download(hub, cache, rows(hub).head)._1)
      val dir = repoDir(cache, "o/A-GGUF")
      val oid = sha256(bytes(8))
      val entry = dir.resolve("snapshots").resolve(C2).resolve("A-Q8_0.gguf")
      assert(Files.readSymbolicLink(entry) == Path.of("../../blobs/" + oid))
      assert(Files.readAllBytes(entry).sameElements(bytes(8)))
      assert(Files.readString(dir.resolve("refs").resolve("main")) == C2)
      assert(scanNames(cache) == List("o/A-GGUF:Q8_0"))
      assert(blobFiles(dir) == List(oid))
      assert(hub.hitsOf("/cdn/" + oid) == 1)
    }

  test("nested paths link with the right number of .."):
    withHub { hub =>
      val files = Seq("sub/X-Q8_0.gguf" -> bytes(5))
      publish(hub, ("o/n", C1, files))
      serve(hub, "o/n", C1, files)
      val cache = newCache()
      assert(download(hub, cache, rows(hub).head)._1)
      val entry = repoDir(cache, "o/n").resolve("snapshots").resolve(C1).resolve("sub/X-Q8_0.gguf")
      assert(Files.readSymbolicLink(entry) == Path.of("../../../blobs/" + sha256(bytes(5))))
    }

  test("a split model downloads all parts and reports progress up to the total"):
    withHub { hub =>
      val files = Seq("X-Q8_0-00001-of-00002.gguf" -> bytes(10), "X-Q8_0-00002-of-00002.gguf" -> bytes(20))
      publish(hub, ("o/s", C1, files))
      serve(hub, "o/s", C1, files)
      val cache = newCache()
      val (done, calls) = download(hub, cache, rows(hub).head)
      assert(done && calls.last == ((30L, 30L)))
      assert(decision.ModelCache.scan(cache).asScala.toList.map(m => (m.name, m.bytes)) == List(("o/s:Q8_0", 30L)))
    }

  test("a checksum mismatch leaves nothing"):
    withHub { hub =>
      val files = Seq("A-Q8_0.gguf" -> bytes(8))
      publish(hub, ("o/A-GGUF", C2, files))
      serve(hub, "o/A-GGUF", C2, files)
      hub.responses.put("/cdn/" + sha256(bytes(8)), (200, bytes(8, seed = 1), Map()))
      val cache = newCache()
      val e = intercept[IOException](download(hub, cache, rows(hub).head))
      assert(e.getMessage == "decision: checksum mismatch for A-Q8_0.gguf")
      val dir = repoDir(cache, "o/A-GGUF")
      assert(blobFiles(dir) == Nil)
      assert(!Files.exists(dir.resolve("snapshots").resolve(C2).resolve("A-Q8_0.gguf")))
    }

  test("a size mismatch leaves nothing"):
    withHub { hub =>
      val files = Seq("A-Q8_0.gguf" -> bytes(8))
      publish(hub, ("o/A-GGUF", C2, files))
      serve(hub, "o/A-GGUF", C2, files)
      hub.responses.put("/cdn/" + sha256(bytes(8)), (200, bytes(7), Map()))
      val cache = newCache()
      val e = intercept[IOException](download(hub, cache, rows(hub).head))
      assert(e.getMessage == "decision: size mismatch for A-Q8_0.gguf: expected 8 bytes, got 7")
      assert(blobFiles(repoDir(cache, "o/A-GGUF")) == Nil)
    }

  test("an HTTP error leaves nothing"):
    withHub { hub =>
      publish(hub, ("o/A-GGUF", C2, Seq("A-Q8_0.gguf" -> bytes(8))))
      val cache = newCache()
      val e = intercept[IOException](download(hub, cache, rows(hub).head))
      assert(e.getMessage == "decision: download of o/A-GGUF:Q8_0 failed: HTTP 404")
      assert(blobFiles(repoDir(cache, "o/A-GGUF")) == Nil)
    }

  test("cancel returns false and leaves nothing"):
    withHub { hub =>
      val files = Seq("A-Q8_0.gguf" -> bytes(300000))
      publish(hub, ("o/A-GGUF", C2, files))
      serve(hub, "o/A-GGUF", C2, files)
      val cache = newCache()
      val (done, _) = download(hub, cache, rows(hub).head, cancelAfter = 0)
      assert(!done)
      val dir = repoDir(cache, "o/A-GGUF")
      assert(blobFiles(dir) == Nil)
      assert(!Files.exists(dir.resolve("snapshots").resolve(C2).resolve("A-Q8_0.gguf")))
      assert(!Files.exists(dir.resolve("refs").resolve("main")))
    }

  test("an existing blob is linked without a request"):
    withHub { hub =>
      val files = Seq("A-Q8_0.gguf" -> bytes(8))
      publish(hub, ("o/A-GGUF", C2, files))
      val cache = newCache()
      val oid = sha256(bytes(8))
      val blobs = Files.createDirectories(repoDir(cache, "o/A-GGUF").resolve("blobs"))
      Files.write(blobs.resolve(oid), bytes(8))
      assert(download(hub, cache, rows(hub).head)._1)
      assert(hub.hitsOf("/o/A-GGUF/resolve/" + C2 + "/A-Q8_0.gguf") == 0 && hub.hitsOf("/cdn/" + oid) == 0)
      assert(scanNames(cache) == List("o/A-GGUF:Q8_0"))
    }

  test("other cached models of the commit are linked after a download"):
    withHub { hub =>
      val files = Seq("A-Q8_0.gguf" -> bytes(8), "A-BF16.gguf" -> bytes(16))
      publish(hub, ("o/A-GGUF", C2, files))
      serve(hub, "o/A-GGUF", C2, files)
      val cache = newCache()
      val dir = repoDir(cache, "o/A-GGUF")
      val q8 = sha256(bytes(8))
      Files.createDirectories(dir.resolve("blobs"))
      Files.write(dir.resolve("blobs").resolve(q8), bytes(8))
      Files.createDirectories(dir.resolve("snapshots").resolve(C1))
      Files.createSymbolicLink(dir.resolve("snapshots").resolve(C1).resolve("A-Q8_0.gguf"), Path.of("../../blobs/" + q8))
      Files.createDirectories(dir.resolve("refs"))
      Files.writeString(dir.resolve("refs").resolve("main"), C1)
      assert(download(hub, cache, rows(hub).find(_.name == "o/A-GGUF:BF16").get)._1)
      assert(Files.exists(dir.resolve("snapshots").resolve(C2).resolve("A-Q8_0.gguf")))
      assert(scanNames(cache) == List("o/A-GGUF:BF16", "o/A-GGUF:Q8_0"))
    }

  test("stale temporary files of the blob are removed"):
    withHub { hub =>
      val files = Seq("A-Q8_0.gguf" -> bytes(8))
      publish(hub, ("o/A-GGUF", C2, files))
      serve(hub, "o/A-GGUF", C2, files)
      val cache = newCache()
      val oid = sha256(bytes(8))
      val blobs = Files.createDirectories(repoDir(cache, "o/A-GGUF").resolve("blobs"))
      Files.write(blobs.resolve(oid + ".decision-old.part"), bytes(3))
      assert(download(hub, cache, rows(hub).head)._1)
      assert(blobFiles(repoDir(cache, "o/A-GGUF")) == List(oid))
    }

  test("degraded mode moves the blob into the snapshot when links fail"):
    withHub { hub =>
      val files = Seq("A-Q8_0.gguf" -> bytes(8))
      publish(hub, ("o/A-GGUF", C2, files))
      serve(hub, "o/A-GGUF", C2, files)
      val cache = newCache()
      val failing: ModelHub.Linker = (_, _) => throw IOException("no symlinks here")
      assert(download(hub, cache, rows(hub).head, linker = failing)._1)
      val dir = repoDir(cache, "o/A-GGUF")
      val entry = dir.resolve("snapshots").resolve(C2).resolve("A-Q8_0.gguf")
      assert(Files.isRegularFile(entry, java.nio.file.LinkOption.NOFOLLOW_LINKS))
      assert(Files.readAllBytes(entry).sameElements(bytes(8)))
      assert(blobFiles(dir) == Nil)
      assert(scanNames(cache) == List("o/A-GGUF:Q8_0"))
    }

  test("a downloaded row named by its path keeps a path name once the account's names are known"):
    withHub { hub =>
      val files = Seq("X-Q8_0.gguf" -> bytes(3), "Y-Q8_0.gguf" -> bytes(4))
      publish(hub, ("o/r", C1, files))
      serve(hub, "o/r", C1, files)
      val cache = newCache()
      val remote = rows(hub)
      assert(download(hub, cache, remote.find(_.name == "o/r/Y-Q8_0.gguf").get)._1)
      val y = repoDir(cache, "o/r").resolve("snapshots").resolve(C1).resolve("Y-Q8_0.gguf")
      val named = decision.ModelCache.scan(cache, ModelHub.namesByRepo(remote.asJava)).asScala.toList
      assert(
        named == List(
          decision.ModelCache.Model("o/r/Y-Q8_0.gguf", 4L, decision.ModelCache.netLogoPathText(y.toAbsolutePath.toString))
        )
      )
    }

  test("a repo's page is its address on the site"):
    assert(ModelHub.pageUrl(URI.create("https://huggingface.co/"), "o/r") == URI.create("https://huggingface.co/o/r"))
