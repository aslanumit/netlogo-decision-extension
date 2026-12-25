import decision.ModelArgs
import java.nio.file.Files
import java.nio.file.Path
import java.util.function.Function
import org.nlogo.api.ExtensionException
import org.scalatest.funsuite.AnyFunSuite
import scala.jdk.CollectionConverters.*

class ModelArgsTest extends AnyFunSuite:
  private def attachTo(dir: Path): Function[String, String] =
    (s: String) => dir.resolve(s).toString

  private val noPath: Function[String, String] =
    (s: String) => fail("must not resolve a path for " + s)

  test("existing .gguf path gives -m and the absolute path as one argument"):
    val dir = Files.createTempDirectory("model args")
    val model = Files.writeString(dir.resolve("m.gguf"), "").toAbsolutePath.normalize
    assert(ModelArgs.resolve("m.gguf", attachTo(dir)).asScala.toList == List("-m", model.toString))
    val upper = Files.writeString(dir.resolve("U.GGUF"), "").toAbsolutePath.normalize
    assert(ModelArgs.resolve("U.GGUF", attachTo(dir)).asScala.toList == List("-m", upper.toString))

  test("missing .gguf file gives the not-found message"):
    val dir = Files.createTempDirectory("model args")
    val e = intercept[ExtensionException](ModelArgs.resolve("missing.gguf", attachTo(dir)))
    val path = dir.resolve("missing.gguf").toAbsolutePath.normalize
    assert(e.getMessage == "decision: model file not found: " + path)

  test("a recommended model gets its server arguments after -hf"):
    val d1 = ModelArgs.resolve("LiquidAI/d1-2B-GGUF:Q4_K_M", noPath).asScala.toList
    assert(d1 == List("-hf", "LiquidAI/d1-2B-GGUF:Q4_K_M", "--no-mmproj", "-b", "4096", "-ub", "4096"))
    val sheep = "umitaslan/NetLogo-MicroSims-Sheep-0.8B-GGUF:BF16"
    assert(ModelArgs.resolve(sheep, noPath).asScala.toList == List("-hf", sheep))

  test("Hugging Face reference gives -hf"):
    val ref = "ggml-org/Qwen3.5-0.8B-Base-GGUF:BF16"
    assert(ModelArgs.resolve(ref, noPath).asScala.toList == List("-hf", ref))

  test("anything else gives the model-must-be message"):
    val e = intercept[ExtensionException](ModelArgs.resolve("no slash", noPath))
    assert(
      e.getMessage ==
        "decision: model must be a .gguf path or a Hugging Face <user>/<repo>[:quant] reference."
    )

  test("~/ path expands to the home folder without the current directory"):
    val home  = Files.createTempDirectory("fake home")
    val model = Files.createDirectories(home.resolve("models")).resolve("m.gguf")
    Files.writeString(model, "")
    val expected = model.toAbsolutePath.normalize.toString
    assert(
      ModelArgs.resolve("~/models/m.gguf", noPath, home).asScala.toList == List("-m", expected)
    )

  test("missing ~/ file names the expanded path"):
    val home = Files.createTempDirectory("fake home")
    val e    = intercept[ExtensionException](ModelArgs.resolve("~/missing.gguf", noPath, home))
    val path = home.resolve("missing.gguf").toAbsolutePath.normalize
    assert(e.getMessage == "decision: model file not found: " + path)

  test("~ without a slash is an ordinary relative name"):
    val dir   = Files.createTempDirectory("model args")
    val model = Files.writeString(dir.resolve("~m.gguf"), "").toAbsolutePath.normalize
    val home  = Files.createTempDirectory("fake home")
    assert(
      ModelArgs.resolve("~m.gguf", attachTo(dir), home).asScala.toList == List("-m", model.toString)
    )

  test("a projector file is resolved like a model path"):
    val dir = Files.createTempDirectory("projector args")
    val file = Files.writeString(dir.resolve("mmproj-x.gguf"), "").toAbsolutePath.normalize
    assert(ModelArgs.resolveProjector("mmproj-x.gguf", attachTo(dir), dir) == file)
    assert(ModelArgs.resolveProjector("~/mmproj-x.gguf", noPath, dir) == file)

  test("a missing or non-gguf projector is refused"):
    val dir = Files.createTempDirectory("projector args")
    val missing = dir.resolve("missing.gguf").toAbsolutePath.normalize
    val e = intercept[ExtensionException](ModelArgs.resolveProjector("missing.gguf", attachTo(dir), dir))
    assert(e.getMessage == "decision: projector file not found: " + missing)
    val e2 = intercept[ExtensionException](ModelArgs.resolveProjector("proj.bin", attachTo(dir), dir))
    assert(e2.getMessage == "decision: the projector must be a .gguf file.")

  test("the projector is added to a file model only, and is part of the registry key"):
    val projector = Path.of("/models/mmproj.gguf")
    val file = java.util.List.of("-m", "/models/m.gguf")
    val withIt = ModelArgs.withProjector(file, projector)
    assert(withIt.asScala.toList == List("-m", "/models/m.gguf", "--mmproj", "/models/mmproj.gguf"))
    assert(ModelArgs.withProjector(file, null) eq file)
    val hf = java.util.List.of("-hf", "user/repo")
    assert(ModelArgs.withProjector(hf, projector) eq hf)
    val binary = Path.of("/bin/llama-server")
    assert(ModelArgs.registryKey(withIt, binary) != ModelArgs.registryKey(file, binary))
