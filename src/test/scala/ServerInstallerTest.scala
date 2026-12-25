import com.sun.net.httpserver.HttpServer
import decision.ServerInstaller
import decision.ServerInstaller.Asset
import java.io.IOException
import java.net.{InetSocketAddress, URI}
import java.nio.file.{Files, Path}
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.{ZipEntry, ZipOutputStream}
import org.scalatest.funsuite.AnyFunSuite

class ServerInstallerTest extends AnyFunSuite:
  private def sha256(bytes: Array[Byte]): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).map(b => f"${b & 0xff}%02x").mkString

  private def tempDir(): Path = Files.createTempDirectory("installer-test")

  private def deleteAll(p: Path): Unit =
    if Files.isDirectory(p, java.nio.file.LinkOption.NOFOLLOW_LINKS) then
      val s = Files.list(p)
      try s.forEach(c => deleteAll(c))
      finally s.close()
    Files.deleteIfExists(p)

  private def makeTarGz(): Array[Byte] =
    val src = tempDir()
    try
      val top = Files.createDirectories(src.resolve("llama-bX"))
      Files.writeString(top.resolve("llama-server"), "#!/bin/sh\necho hi\n")
      Files.writeString(top.resolve("libllama.0.dylib"), "lib")
      Files.createSymbolicLink(top.resolve("libllama.dylib"), Path.of("libllama.0.dylib"))
      val out = src.resolve("a.tar.gz")
      val pb = new ProcessBuilder("tar", "-czf", out.toString, "-C", src.toString, "llama-bX")
      assert(pb.inheritIO().start().waitFor() == 0)
      Files.readAllBytes(out)
    finally deleteAll(src)

  private def makeZip(): Array[Byte] =
    val bos = new java.io.ByteArrayOutputStream()
    val z = new ZipOutputStream(bos)
    z.putNextEntry(new ZipEntry("llama-server.exe"))
    z.write("MZ".getBytes("US-ASCII"))
    z.closeEntry()
    z.putNextEntry(new ZipEntry("ggml.dll"))
    z.write("dll".getBytes("US-ASCII"))
    z.closeEntry()
    z.close()
    bos.toByteArray

  private enum Mode:
    case Good, Error500, Truncated

  private class Fixture(val files: Map[String, Array[Byte]]):
    val requests = new AtomicInteger(0)
    @volatile var mode: Mode = Mode.Good
    private val server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0)
    server.createContext(
      "/",
      ex =>
        requests.incrementAndGet()
        val name = ex.getRequestURI.getPath.stripPrefix("/")
        val body = files.getOrElse(name, Array.emptyByteArray)
        mode match
          case Mode.Error500 =>
            ex.sendResponseHeaders(500, -1)
          case Mode.Truncated =>
            ex.sendResponseHeaders(200, body.length.toLong + 1000)
            ex.getResponseBody.write(body, 0, body.length / 2)
            ex.getResponseBody.flush()
          case Mode.Good =>
            ex.sendResponseHeaders(200, body.length.toLong)
            ex.getResponseBody.write(body)
        ex.close()
    )
    server.start()
    def url: URI = URI.create("http://127.0.0.1:" + server.getAddress.getPort + "/")
    def stop(): Unit = server.stop(0)

  private def withFixture[T](files: Map[String, Array[Byte]])(
      body: (Fixture, Path) => T
  ): T =
    val fx = new Fixture(files)
    val root = tempDir()
    try body(fx, root)
    finally
      fx.stop()
      deleteAll(root)

  private def listing(root: Path): List[String] =
    val s = Files.list(root)
    try s.toArray.toList.map(_.toString)
    finally s.close()

  test("assetFor maps platforms to the pinned assets"):
    val a = ServerInstaller.assetFor("Mac OS X", "aarch64")
    assert(a.name == "llama-b11960-bin-macos-arm64.tar.gz")
    assert(a.sha256 == "58e5a5e1d7c2bf66cedd9c29e0323f3e570660a70a1e2156d32eed08f4cc1e3c")
    val b = ServerInstaller.assetFor("Mac OS X", "x86_64")
    assert(b.name == "llama-b11960-bin-macos-x64.tar.gz")
    assert(b.sha256 == "d1e6c9ddcaed9a3b1bb8f3d946bdb3481c7b919357a4029dcb747762397f1da5")
    val c = ServerInstaller.assetFor("Linux", "amd64")
    assert(c.name == "llama-b11960-bin-ubuntu-x64.tar.gz")
    assert(c.sha256 == "31cc3a6bc638ac6c48dc4b1b74888f1eaadf3d14227c1e5f67daf9a49541d97a")
    assert(ServerInstaller.assetFor("Linux", "x86_64") == c)
    val d = ServerInstaller.assetFor("Windows 11", "amd64")
    assert(d.name == "llama-b11960-bin-win-cpu-x64.zip")
    assert(d.sha256 == "73f962f82850d244db47eaacb9d913637027b82399124324298576d58c5f4287")

  test("assetFor rejects unsupported platforms"):
    val e = intercept[UnsupportedOperationException](
      ServerInstaller.assetFor("Linux", "aarch64")
    )
    assert(
      e.getMessage == "decision: unsupported platform Linux/aarch64; use decision:set-server-path."
    )

  test("default base url is the pinned release"):
    assert(
      ServerInstaller.DEFAULT_BASE_URL.toString ==
        "https://github.com/ggml-org/llama.cpp/releases/download/b11960/"
    )

  test("installs from tar.gz and zip"):
    val tgz = makeTarGz()
    val zip = makeZip()
    val files = Map("fx.tar.gz" -> tgz, "fy.zip" -> zip)
    withFixture(files): (fx, root) =>
      val bin = ServerInstaller.ensureInstalled(root, fx.url, Asset("fx.tar.gz", sha256(tgz)))
      assert(Files.isRegularFile(bin) && Files.isExecutable(bin))
      assert(bin.getFileName.toString == "llama-server")
      assert(bin.startsWith(root.resolve("llama.cpp").resolve("b11960").resolve("fx")))
      val link = bin.getParent.resolve("libllama.dylib")
      assert(Files.isSymbolicLink(link))
      assert(Files.readSymbolicLink(link) == Path.of("libllama.0.dylib"))

      val exe = ServerInstaller.ensureInstalled(root, fx.url, Asset("fy.zip", sha256(zip)))
      assert(exe.getFileName.toString == "llama-server.exe")
      assert(Files.isRegularFile(exe) && Files.isExecutable(exe))
      assert(Files.exists(exe.getParent.resolve("ggml.dll")))

  test("second call does not download"):
    val tgz = makeTarGz()
    withFixture(Map("fx.tar.gz" -> tgz)): (fx, root) =>
      val asset = Asset("fx.tar.gz", sha256(tgz))
      val first = ServerInstaller.ensureInstalled(root, fx.url, asset)
      val second = ServerInstaller.ensureInstalled(root, fx.url, asset)
      assert(first == second)
      assert(fx.requests.get() == 1)

  test("failed download leaves no install"):
    val tgz = makeTarGz()
    withFixture(Map("fx.tar.gz" -> tgz)): (fx, root) =>
      val good = Asset("fx.tar.gz", sha256(tgz))
      def noTrace(): Unit =
        assert(!Files.exists(root.resolve("llama.cpp").resolve("b11960").resolve("fx")))
        val left = listing(root).filterNot(_.endsWith("llama.cpp"))
        assert(left.isEmpty, left)
        val inner = root.resolve("llama.cpp")
        if Files.exists(inner) then
          assert(listing(inner).forall(_.endsWith("b11960")))
          val v = inner.resolve("b11960")
          if Files.exists(v) then assert(listing(v).isEmpty)

      fx.mode = Mode.Error500
      val e1 = intercept[IOException](ServerInstaller.ensureInstalled(root, fx.url, good))
      assert(e1.getMessage.startsWith("decision: "))
      noTrace()

      fx.mode = Mode.Truncated
      val e2 = intercept[IOException](ServerInstaller.ensureInstalled(root, fx.url, good))
      assert(e2.getMessage.startsWith("decision: "))
      noTrace()

      fx.mode = Mode.Good
      val bad = Asset("fx.tar.gz", "0" * 64)
      val e3 = intercept[IOException](ServerInstaller.ensureInstalled(root, fx.url, bad))
      assert(e3.getMessage.startsWith("decision: checksum mismatch for fx.tar.gz"))
      noTrace()

      val bin = ServerInstaller.ensureInstalled(root, fx.url, good)
      assert(Files.isExecutable(bin))

  test("invalid archive fails cleanly and leaves nothing behind"):
    val junk = "this is not a tar.gz".getBytes("US-ASCII")
    val empty = makeEmptyTarGz()
    withFixture(Map("bad.tar.gz" -> junk, "empty.tar.gz" -> empty)): (fx, root) =>
      for (name, bytes) <- Seq("bad.tar.gz" -> junk, "empty.tar.gz" -> empty) do
        val e = intercept[IOException](
          ServerInstaller.ensureInstalled(root, fx.url, Asset(name, sha256(bytes)))
        )
        assert(e.getMessage.startsWith("decision: "), e.getMessage)
        val base = name.stripSuffix(".tar.gz")
        assert(!Files.exists(root.resolve("llama.cpp").resolve("b11960").resolve(base)))
        val left = listing(root).filterNot(_.endsWith("llama.cpp"))
        assert(left.isEmpty, left)

  private def makeEmptyTarGz(): Array[Byte] =
    val src = tempDir()
    try
      Files.createDirectories(src.resolve("d"))
      Files.writeString(src.resolve("d").resolve("readme.txt"), "x")
      val out = src.resolve("a.tar.gz")
      val pb = new ProcessBuilder("tar", "-czf", out.toString, "-C", src.toString, "d")
      assert(pb.inheritIO().start().waitFor() == 0)
      Files.readAllBytes(out)
    finally deleteAll(src)
