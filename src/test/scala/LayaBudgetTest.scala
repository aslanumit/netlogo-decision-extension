import decision.LayaBudget
import org.scalatest.funsuite.AnyFunSuite

class LayaBudgetTest extends AnyFunSuite:
  private def labels(xs: String*) = java.util.List.of(xs*)

  test("fits"):
    LayaBudget.check(38, Array(1, 1), labels("A", "B"), 64) // needed 64

  test("head too long"):
    val e = intercept[IllegalArgumentException](
      LayaBudget.check(40, Array(1, 1), labels("A", "B"), 64)
    )
    assert(
      e.getMessage == "decision: the context and labels need 66 tokens including a safety margin, " +
        "but this model allows 64 for them. Shorten the context or the labels."
    )

  test("label too long"):
    val e = intercept[IllegalArgumentException](
      LayaBudget.check(1, Array(47, 1), labels("L", "B"), 1000)
    )
    assert(
      e.getMessage == "decision: label \"L\" is 47 tokens; this model allows at most 46 tokens " +
        "per label (48 less a safety margin of 2)."
    )

  test("label at the limit"):
    LayaBudget.check(1, Array(46), labels("L"), 1000)
