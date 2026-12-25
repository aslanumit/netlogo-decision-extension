import decision.Readout
import org.scalatest.funsuite.AnyFunSuite
import scala.jdk.CollectionConverters.*

class ReadoutTest extends AnyFunSuite:
  private val msg = "decision: labels must be a non-empty list of distinct strings."

  test("validateLabels rejects empty, duplicate and non-string labels"):
    val e1 = intercept[IllegalArgumentException](Readout.validateLabels(List.empty[Any].asJava))
    assert(e1.getMessage == msg)
    val e2 = intercept[IllegalArgumentException](Readout.validateLabels(List("A", "A").asJava))
    assert(e2.getMessage == msg)
    val e3 = intercept[IllegalArgumentException](
      Readout.validateLabels(List[Any]("A", Double.box(1.0)).asJava)
    )
    assert(e3.getMessage == msg)

  test("validateLabels rejects the empty string"):
    val e = intercept[IllegalArgumentException](Readout.validateLabels(List("", "A").asJava))
    assert(e.getMessage == msg)

  test("normalize rejects all-zero and non-finite sums with the decision prefix"):
    List(Array(0.0, 0.0), Array(Double.NaN, 1.0), Array(Double.PositiveInfinity, 1.0)).foreach: p =>
      val e = intercept[IllegalArgumentException](Readout.normalize(p))
      assert(e.getMessage.startsWith("decision: "))

  test("validateLabels accepts distinct strings"):
    assert(Readout.validateLabels(List("A", "B").asJava).asScala.toList == List("A", "B"))

  test("normalize sums to one"):
    val p = Readout.normalize(Array(1.0, 3.0))
    assert(p(0) == 0.25 && p(1) == 0.75)

  test("argmax picks the largest; ties use randomBelow"):
    assert(Readout.argmax(Array(0.2, 0.7, 0.1), _ => fail("no tie")) == 1)
    assert(
      Readout.argmax(
        Array(0.4, 0.2, 0.4),
        n =>
          assert(n == 2)
          1
      ) == 2
    )
