import decision.LlamaClient
import java.io.IOException
import org.scalatest.funsuite.AnyFunSuite

class LlamaClientTest extends AnyFunSuite:
  private def withFake[T](body: (FakeLlamaServer, LlamaClient) => T): T =
    val fake = FakeLlamaServer.start(0)
    try body(fake, new LlamaClient(fake.port()))
    finally fake.stop()

  test("client reports healthy"):
    withFake((_, c) => assert(c.healthy()))

  test("client tokenizes and reads label probabilities"):
    withFake: (_, c) =>
      val ids = Array("A", "B", "C").map(l => c.tokenize(" " + l))
      assert(ids.forall(_.length == 1))
      assert(ids(0)(0) == 100065)
      val p = c.labelProbabilities("Question\nAnswer:", ids.map(_(0)))
      val expected = Array(1.0 / 6, 2.0 / 6, 3.0 / 6)
      assert(p.zip(expected).forall((a, b) => math.abs(a - b) < 1e-12))

  test("client sends prompt with special characters unchanged"):
    withFake: (fake, c) =>
      val prompt = "say \"hi\"\\n \u00e9 \ud83d\ude00\tend\nAnswer:"
      c.labelProbabilities(prompt, Array(100065, 100066))
      assert(fake.lastPrompt() == prompt)
      val got = fake.lastPrompt()
      assert(got.codePoints().anyMatch(_ == 0xE9))
      assert(got.codePoints().anyMatch(_ == 0x1F600))
      assert(got.contains("\t"))

  test("client fails clearly when a label is missing from the response"):
    withFake: (_, c) =>
      val e = intercept[IOException](c.labelProbabilities("DROP\nAnswer:", Array(100065, 100066)))
      assert(e.getMessage.startsWith("decision: "))
      assert(e.getMessage.contains("100066"))

  test("client fails when nothing is listening"):
    val c = new LlamaClient(1) // nothing listens here
    intercept[IOException](c.tokenize(" A"))
    assert(!c.healthy())

  private def withDecisionFake[T](body: (FakeLlamaServer, LlamaClient) => T): T =
    val fake = FakeLlamaServer.start(0, "-m", "/tmp/fake-laya-decision.gguf")
    try body(fake, new LlamaClient(fake.port()))
    finally fake.stop()

  private def close(p: Array[Double], expected: Array[Double]): Boolean =
    p.length == expected.length && p.zip(expected).forall((a, b) => math.abs(a - b) < 1e-12)

  test("plain fake is not a decision model"):
    withFake((_, c) => assert(!c.isDecisionModel()))

  test("decision fake reports decisions and its model path"):
    withDecisionFake: (_, c) =>
      assert(c.isDecisionModel())
      assert(c.modelPath() == "/tmp/fake-laya-decision.gguf")

  test("choiceProbabilities sends the fields and reads probabilities"):
    withDecisionFake: (fake, c) =>
      val labels = java.util.List.of("turn left", "go straight", "turn right")
      val p      = c.choiceProbabilities("Pick a heading.", "energy 3", labels)
      assert(close(p, Array(1.0 / 6, 2.0 / 6, 3.0 / 6)))
      assert(fake.lastInstructions() == "Pick a heading.")
      assert(fake.lastState() == "energy 3")

  test("choiceProbabilities escapes and matches labels"):
    withDecisionFake: (fake, c) =>
      val labels = java.util.List.of("say \"hi\"", "caf\u00e9", "a\\b")
      val p      = c.choiceProbabilities("line1\nline2", "s", labels)
      assert(close(p, Array(1.0 / 6, 2.0 / 6, 3.0 / 6)))
      assert(fake.lastInstructions() == "line1\nline2")
      assert(fake.lastLabels() == labels)
      assert(fake.lastLabels().get(1).codePoints().anyMatch(_ == 0xe9))

  test("missing label fails clearly"):
    withDecisionFake: (_, c) =>
      val e = intercept[IOException](
        c.choiceProbabilities("Q", "DROP", java.util.List.of("A", "B", "C"))
      )
      assert(e.getMessage.startsWith("decision: label \""))
      assert(e.getMessage.contains("\"C\""))

  test("non-decision server gives HTTP 501"):
    withFake: (_, c) =>
      val e = intercept[IOException](c.choiceProbabilities("Q", "s", java.util.List.of("A", "B")))
      assert(e.getMessage.contains("/v1/systemone returned HTTP 501"))

  test("a request without a picture has the pinned shape"):
    withFake: (fake, c) =>
      c.labelProbabilities("Q\nAnswer:", Array(100065, 100066))
      assert(
        fake.lastCompletionBody() ==
          "{\"prompt\":\"Q\\nAnswer:\",\"n_predict\":1,\"n_probs\":2,\"post_sampling_probs\":true," +
          "\"samplers\":[\"temperature\"],\"temperature\":1,\"top_k\":0,\"top_p\":1,\"min_p\":0," +
          "\"logit_bias\":[[100065,100],[100066,100]],\"cache_prompt\":false}"
      )
      assert(fake.lastImage() == "")

  private val rules = "You are a sheep. " * 30 + "\n" // longer than MIN_SHARED_CHARS
  private val ids   = Array(100065, 100066)

  test("a long shared text is read once, and every request continues after it"):
    withFake: (fake, c) =>
      val prompts = Seq("Energy 5", "Energy 7", "Energy 51").map(s => rules + s + "\nAnswer:")
      for p <- prompts do assert(close(c.labelProbabilitiesAfter(rules, p, ids), Array(1.0 / 3, 2.0 / 3)))
      assert(fake.completions() == 4) // the rules, then one request per prompt
      assert(fake.lastPrompt() == prompts.last)
      assert(fake.lastCompletionBody().endsWith("\"cache_prompt\":true}"))

  test("a short shared text changes nothing about the request"):
    withFake: (fake, c) =>
      c.labelProbabilitiesAfter("Rules.\n", "Rules.\nQ\nAnswer:", ids)
      assert(fake.completions() == 1)
      assert(fake.lastCompletionBody().endsWith("\"cache_prompt\":false}"))

  test("another client's text in between is noticed, and the shared text is read again"):
    withFake: (fake, c) =>
      val other = new LlamaClient(fake.port())
      c.labelProbabilitiesAfter(rules, rules + "a", ids) // 2 requests
      other.labelProbabilitiesAfter("Wolf. " + rules, "Wolf. " + rules + "b", ids) // 2
      c.labelProbabilitiesAfter(rules, rules + "c", ids) // starts at 0, so: rules and prompt again
      assert(fake.completions() == 7)
      c.labelProbabilitiesAfter(rules, rules + "d", ids)
      assert(fake.completions() == 8)

  test("the same prompt twice does not start later the second time"):
    withFake: (fake, c) =>
      c.labelProbabilitiesAfter(rules, rules + "Energy 5", ids)
      c.labelProbabilitiesAfter(rules, rules + "Energy 5", ids) // reuses all but its end: asked again
      assert(fake.completions() == 5)

  test("a model that reuses any overlap goes back to the shared text before every request"):
    withFake: (fake, c) =>
      fake.reuse(FakeLlamaServer.Reuse.OVERLAP)
      for i <- 1 to 4 do c.labelProbabilitiesAfter(rules, rules + "Energy " + i, ids)
      // the first is 2 requests, the next three overlap in "Energy " and are 3 each
      assert(fake.completions() == 11)
      c.labelProbabilitiesAfter(rules, rules + "Energy 5", ids)
      c.labelProbabilitiesAfter(rules, rules + "Energy 6", ids)
      assert(fake.completions() == 15)

  test("a server that reuses nothing gets whole prompts, after one attempt"):
    withFake: (fake, c) =>
      fake.reuse(FakeLlamaServer.Reuse.NONE)
      assert(close(c.labelProbabilitiesAfter(rules, rules + "a", ids), Array(1.0 / 3, 2.0 / 3)))
      val before = fake.completions()
      c.labelProbabilitiesAfter(rules, rules + "b", ids)
      assert(fake.completions() == before + 1)
      assert(fake.lastCompletionBody().endsWith("\"cache_prompt\":false}"))

  test("a request with a picture sends the prompt as an object, other fields unchanged"):
    val fake = FakeLlamaServer.start(0, "-m", "/tmp/m.gguf", "--mmproj", "/tmp/p.gguf")
    try
      val c = new LlamaClient(fake.port())
      val info = c.mediaInfo()
      assert(info.vision() && info.marker() == FakeLlamaServer.MEDIA_MARKER)
      val p = c.labelProbabilities(info.marker() + "Q\nAnswer:", "aGVsbG8=", Array(100065, 100066, 100067))
      assert(fake.lastImage() == "aGVsbG8=")
      assert(fake.lastPrompt() == FakeLlamaServer.MEDIA_MARKER + "Q\nAnswer:")
      assert(
        fake.lastCompletionBody() ==
          "{\"prompt\":{\"prompt_string\":\"" + FakeLlamaServer.MEDIA_MARKER + "Q\\nAnswer:\"," +
          "\"multimodal_data\":[\"aGVsbG8=\"]},\"n_predict\":1,\"n_probs\":3,\"post_sampling_probs\":true," +
          "\"samplers\":[\"temperature\"],\"temperature\":1,\"top_k\":0,\"top_p\":1,\"min_p\":0," +
          "\"logit_bias\":[[100065,100],[100066,100],[100067,100]],\"cache_prompt\":false}"
      )
      // the fake reverses the probabilities when a picture arrives
      assert(p.zip(Array(3.0 / 6, 2.0 / 6, 1.0 / 6)).forall((a, b) => math.abs(a - b) < 1e-12))
    finally fake.stop()

  test("a picture for a server without a projector, or without the marker, is an error"):
    withFake: (_, c) =>
      assert(!c.mediaInfo().vision())
      val e = intercept[IOException](c.labelProbabilities("Q\nAnswer:", "aGVsbG8=", Array(100065, 100066)))
      assert(e.getMessage.contains("HTTP 400") && e.getMessage.contains("mmproj"))
    val fake = FakeLlamaServer.start(0, "--mmproj", "/tmp/p.gguf")
    try
      val e = intercept[IOException](
        new LlamaClient(fake.port()).labelProbabilities("Q\nAnswer:", "aGVsbG8=", Array(100065, 100066))
      )
      assert(e.getMessage.contains("media markers"))
    finally fake.stop()
