import java.io.File
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.attribute.PosixFilePermissions

import org.nlogo.headless.TestLanguage

import scala.jdk.CollectionConverters.*

object Tests {
  val testFileNames = Seq("tests.txt")
  val testFiles     = testFileNames.map( (f) => (new File(f)).getCanonicalFile )

  val target: Path = Path.of("target").toAbsolutePath

  // Keep the pids file, logs and installs out of the user's home.
  System.setProperty("decision.cache.dir", target.resolve("test-cache").toString)

  /**
   * Writes target/<name>, an executable script that runs FakeLlamaServer with FAKE_LLAMA_PID_DIR
   * set to target/<pidDirName>, and empties that directory. Returns (script, pid dir).
   */
  def writeFakeServer(name: String, pidDirName: String): (Path, Path) = {
    val pidDir = target.resolve(pidDirName)
    Files.createDirectories(pidDir)
    val old = Files.list(pidDir)
    try old.iterator.asScala.foreach(p => Files.delete(p))
    finally old.close()
    val java = Path.of(System.getProperty("java.home"), "bin", "java")
    val src = Path.of("src/test/java/FakeLlamaServer.java").toAbsolutePath
    val script = target.resolve(name)
    Files.writeString(
      script,
      "#!/bin/sh\n" +
        s"""export FAKE_LLAMA_PID_DIR="$pidDir"\n""" +
        s"""exec "$java" "$src" "$$@"\n"""
    )
    Files.setPosixFilePermissions(script, PosixFilePermissions.fromString("rwxr-xr-x"))
    (script, pidDir)
  }

  /** Used by tests.txt as decision:set-server-path "target/fake-llama-server". */
  val (fakeServer, fakePids) = writeFakeServer("fake-llama-server", "fake-pids")

  /** Writes target/<name>, a GGUF file with only the given metadata. */
  def writeGgufFixture(name: String, kv: (String, Object)*): Path = {
    val file = target.resolve(name)
    val map  = new java.util.LinkedHashMap[String, Object]()
    kv.foreach { case (k, v) => map.put(k, v) }
    FakeLlamaServer.writeGguf(file, map)
    file
  }

  // Decision-model fixtures for tests.txt; "decision" in the name puts the fake in decision mode.
  writeGgufFixture(
    "fake-laya-decision.gguf",
    "general.architecture"                 -> "modern-bert",
    "modern-bert.decision.type"            -> "laya",
    "modern-bert.decision.max_head_tokens" -> java.lang.Long.valueOf(100L)
  )
  writeGgufFixture(
    "fake-kev-decision.gguf",
    "general.architecture"     -> "qwen35",
    "qwen35.decision.type"     -> "kev"
  )
  writeGgufFixture(
    "fake-laya-nobudget-decision.gguf",
    "general.architecture"      -> "modern-bert",
    "modern-bert.decision.type" -> "laya"
  )

  // A model file whose name does not say "decision" (a token model), and a projector file for it.
  // The fake takes pictures when it is started with --mmproj.
  writeGgufFixture("fake-model.gguf", "general.architecture" -> "qwen35")
  writeGgufFixture("fake-mmproj.gguf", "general.architecture" -> "clip")
}

class Tests extends TestLanguage(Tests.testFiles)
