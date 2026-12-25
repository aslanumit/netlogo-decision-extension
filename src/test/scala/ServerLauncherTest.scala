import decision.LlamaClient
import decision.ProcessServerLauncher
import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.attribute.PosixFilePermissions
import java.time.Duration
import scala.collection.mutable.ListBuffer
import org.scalatest.funsuite.AnyFunSuite
import scala.jdk.CollectionConverters.*

class ServerLauncherTest extends AnyFunSuite:
  private def script(dir: Path, name: String, body: String): Path =
    val p = dir.resolve(name)
    Files.writeString(p, "#!/bin/sh\n" + body + "\n")
    Files.setPosixFilePermissions(p, PosixFilePermissions.fromString("rwxr-xr-x"))
    p

  test("launcher starts the fake and waits for health"):
    val dir = Files.createTempDirectory("launcher-test")
    val fakeSrc = Path.of("src/test/java/FakeLlamaServer.java").toAbsolutePath
    val java = Path.of(System.getProperty("java.home"), "bin", "java")
    val bin = script(dir, "fake-server.sh", s"""exec "$java" "$fakeSrc" "$$@"""")
    val launcher = new ProcessServerLauncher(dir.resolve("servers.pids"))
    val l = launcher.launch(bin, List("-m", "/some path/model.gguf").asJava, dir.resolve("logs"))
    try
      assert(new LlamaClient(l.port()).healthy())
      assert(Files.exists(l.log()))
      val fields = Files.readString(dir.resolve("servers.pids")).trim.split("\\s+")
      assert(fields.length == 3)
      assert(fields(0) == l.process().pid().toString)
      assert(fields(1) == ProcessHandle.current().pid().toString)
      assert(fields(2) == l.process().info().startInstant().get().toEpochMilli.toString)
      assert(l.pidsFile() == dir.resolve("servers.pids"))
    finally l.process().destroyForcibly()

  test("launcher reports progress while the server is still starting"):
    val dir = Files.createTempDirectory("launcher-test")
    val fakeSrc = Path.of("src/test/java/FakeLlamaServer.java").toAbsolutePath
    val java = Path.of(System.getProperty("java.home"), "bin", "java")
    val bin = script(dir, "slow-server.sh", s"""sleep 2\nexec "$java" "$fakeSrc" "$$@"""")
    val launcher = new ProcessServerLauncher(dir.resolve("servers.pids"), Duration.ofMillis(300))
    val lines = ListBuffer.empty[String]
    val l = launcher.launch(bin, List.empty[String].asJava, dir.resolve("logs"), line => lines += line)
    try
      assert(lines.nonEmpty)
      assert(lines.forall(_.startsWith("decision: still starting llama-server (")))
    finally l.process().destroyForcibly()

  test("tail reads only the end of a huge log and survives a malformed byte"):
    val dir = Files.createTempDirectory("launcher-test")
    val log = dir.resolve("big.log")
    val out = new java.io.ByteArrayOutputStream()
    for i <- 1 to 40000 do out.write(s"line $i padding padding padding\n".getBytes("UTF-8"))
    out.write("bad \u00ff byte\n".getBytes("ISO-8859-1"))
    for i <- 1 to 19 do out.write(s"last $i\n".getBytes("UTF-8"))
    Files.write(log, out.toByteArray)
    assert(Files.size(log) > 1000000)
    val start = System.nanoTime
    val lines = ProcessServerLauncher.tail(log).split("\n").toList
    assert((System.nanoTime - start) / 1000000 < 1000)
    assert(lines.size == 20)
    assert(lines.head.startsWith("bad ") && lines.head.contains("\ufffd"))
    assert(lines.last == "last 19")

  test("tail of a missing log says so"):
    val dir = Files.createTempDirectory("launcher-test")
    assert(ProcessServerLauncher.tail(dir.resolve("nope.log")).startsWith("(log unreadable"))

  test("launcher reports a missing binary with the decision prefix"):
    val dir = Files.createTempDirectory("launcher-test")
    val bin = dir.resolve("no-such-binary")
    val launcher = new ProcessServerLauncher(dir.resolve("servers.pids"))
    val e =
      intercept[IOException](launcher.launch(bin, List.empty[String].asJava, dir.resolve("logs")))
    assert(e.getMessage.startsWith("decision: "))
    assert(e.getMessage.contains(bin.toString))

  test("launcher reports a non-executable binary with the decision prefix"):
    val dir = Files.createTempDirectory("launcher-test")
    val bin = dir.resolve("not-executable")
    Files.writeString(bin, "#!/bin/sh\nexit 0\n")
    Files.setPosixFilePermissions(bin, PosixFilePermissions.fromString("rw-r--r--"))
    val launcher = new ProcessServerLauncher(dir.resolve("servers.pids"))
    val e =
      intercept[IOException](launcher.launch(bin, List.empty[String].asJava, dir.resolve("logs")))
    assert(e.getMessage.startsWith("decision: "))
    assert(e.getMessage.contains(bin.toString))

  test("launcher reports early exit with log tail"):
    val dir = Files.createTempDirectory("launcher-test")
    val bin = script(dir, "boom.sh", "echo boom\nexit 1")
    val launcher = new ProcessServerLauncher(dir.resolve("servers.pids"))
    val e =
      intercept[IOException](launcher.launch(bin, List.empty[String].asJava, dir.resolve("logs")))
    assert(e.getMessage.startsWith("decision: llama-server stopped unexpectedly"))
    assert(e.getMessage.contains("boom"))
