import decision.MenuRegistry
import java.util.UUID
import java.util.function.Consumer
import org.scalatest.funsuite.AnyFunSuite
import scala.collection.mutable.ListBuffer

class MenuRegistryTest extends AnyFunSuite:
  /** Actions are their own labels; the callbacks record "offer X" and "revoke X". */
  private class Recorder:
    val calls = ListBuffer[String]()
    val offer: Consumer[Object] = a => calls += "offer " + a
    val revoke: Consumer[Object] = a => calls += "revoke " + a

  private def id(): String = UUID.randomUUID().toString

  test("the first attach offers its action, later ones do not"):
    val r = Recorder()
    val (a, b) = (id(), id())
    MenuRegistry.attach(a, "A", r.offer)
    MenuRegistry.attach(b, "B", r.offer)
    assert(r.calls.toList == List("offer A"))
    MenuRegistry.detach(b, r.offer, r.revoke)
    MenuRegistry.detach(a, r.offer, r.revoke)

  test("attaching the same workspace twice offers once"):
    val r = Recorder()
    val a = id()
    MenuRegistry.attach(a, "A", r.offer)
    MenuRegistry.attach(a, "A", r.offer)
    assert(r.calls.toList == List("offer A"))
    MenuRegistry.detach(a, r.offer, r.revoke)

  test("detaching the offered workspace hands the slot to the next"):
    val r = Recorder()
    val (a, b) = (id(), id())
    MenuRegistry.attach(a, "A", r.offer)
    MenuRegistry.attach(b, "B", r.offer)
    MenuRegistry.detach(a, r.offer, r.revoke)
    assert(r.calls.toList == List("offer A", "revoke A", "offer B"))
    MenuRegistry.detach(b, r.offer, r.revoke)

  test("detaching a workspace that is not offered changes nothing"):
    val r = Recorder()
    val (a, b) = (id(), id())
    MenuRegistry.attach(a, "A", r.offer)
    MenuRegistry.attach(b, "B", r.offer)
    MenuRegistry.detach(b, r.offer, r.revoke)
    assert(r.calls.toList == List("offer A"))
    MenuRegistry.detach(a, r.offer, r.revoke)

  test("detaching the last workspace revokes and offers nothing"):
    val r = Recorder()
    val a = id()
    MenuRegistry.attach(a, "A", r.offer)
    MenuRegistry.detach(a, r.offer, r.revoke)
    assert(r.calls.toList == List("offer A", "revoke A"))

  test("detaching an unknown workspace does nothing"):
    val r = Recorder()
    MenuRegistry.detach(id(), r.offer, r.revoke)
    assert(r.calls.isEmpty)
