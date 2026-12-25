import decision.DecisionInfo
import decision.GgufMetadata
import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import org.scalatest.funsuite.AnyFunSuite

class GgufMetadataTest extends AnyFunSuite:
  private val dir: Path = Path.of("target", "gguf-test").toAbsolutePath
  Files.createDirectories(dir)

  private def gguf(name: String, kv: (String, Object)*): Path =
    val file = dir.resolve(name)
    val map  = new java.util.LinkedHashMap[String, Object]()
    kv.foreach((k, v) => map.put(k, v))
    FakeLlamaServer.writeGguf(file, map)
    file

  private def layaFile(): Path =
    gguf(
      "laya.gguf",
      "general.architecture"                 -> "modern-bert",
      "tokenizer.ggml.tokens"                -> java.util.List.of("a", "b", "c"),
      "modern-bert.decision.type"            -> "laya",
      "modern-bert.decision.max_head_tokens" -> java.lang.Long.valueOf(192L)
    )

  test("reads strings and integers and skips arrays"):
    val meta = GgufMetadata.read(layaFile())
    assert(meta.get("modern-bert.decision.max_head_tokens") == java.lang.Long.valueOf(192L))
    assert(meta.get("modern-bert.decision.type") == "laya")
    assert(meta.get("general.architecture") == "modern-bert")
    assert(!meta.containsKey("tokenizer.ggml.tokens"))

  test("decision info of a Laya file"):
    val info = DecisionInfo.fromMetadata(GgufMetadata.read(layaFile()))
    assert(info == new DecisionInfo("laya", 192L))
    assert(info.isLaya)

  test("decision info of a plain model"):
    val file = gguf("plain.gguf", "general.architecture" -> "qwen35")
    val info = DecisionInfo.fromMetadata(GgufMetadata.read(file))
    assert(info == new DecisionInfo(null, 0L))
    assert(!info.isLaya)

  test("rejects a non-GGUF file"):
    val file = dir.resolve("hello.gguf")
    Files.writeString(file, "hello")
    val e = intercept[IOException](GgufMetadata.read(file))
    assert(e.getMessage == "decision: not a GGUF file: " + file)
