import decision.Prompt
import org.scalatest.funsuite.AnyFunSuite
import scala.jdk.CollectionConverters.*

class PromptTest extends AnyFunSuite:
  test("assemble joins non-empty parts and ends with Answer:"):
    assert(
      Prompt.assemble("Rules.", "xcor 3.5, ycor -2.", "energy 3.") ==
        "Rules.\nxcor 3.5, ycor -2.\nenergy 3.\nAnswer:"
    )

  test("assemble skips empty parts"):
    assert(Prompt.assemble("", "", "energy 3.") == "energy 3.\nAnswer:")
    assert(Prompt.assemble(null, null, null) == "Answer:")

  test("the shared start is the context with its newline"):
    assert(Prompt.shared("Rules.") == "Rules.\n" && Prompt.shared("") == "" && Prompt.shared(null) == "")
    assert(Prompt.assemble("Rules.", "", "energy 3.").startsWith(Prompt.shared("Rules.")))

  test("propertiesLine"):
    val pairs = List(
      java.util.Map.entry("xcor", "3.5"),
      java.util.Map.entry("ycor", "-2"),
      java.util.Map.entry("color", "15"),
      java.util.Map.entry("pcolor", "55")
    )
    assert(Prompt.propertiesLine(pairs.asJava) == "xcor 3.5, ycor -2, color 15, pcolor 55.")
    assert(Prompt.propertiesLine(List.empty[java.util.Map.Entry[String, String]].asJava) == "")

  test("instructions fall back to the default question"):
    assert(Prompt.instructions("") == "Pick the best option.")
    assert(Prompt.instructions(null) == "Pick the best option.")
    assert(Prompt.instructions("Pick a heading.") == "Pick a heading.")

  test("decisionState joins non-empty parts without Answer:"):
    assert(Prompt.decisionState("xcor 1.", "energy 3") == "xcor 1.\nenergy 3")
    assert(Prompt.decisionState("", "energy 3") == "energy 3")
    assert(Prompt.decisionState("", "") == "")

  test("decisionPrompt is the question, then the state"):
    assert(Prompt.decisionPrompt("Q", "") == "Q")
    assert(Prompt.decisionPrompt("Q", "energy 3") == "Q\nenergy 3")
