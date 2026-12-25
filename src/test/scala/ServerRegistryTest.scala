import decision.ServerLauncher
import decision.ServerRegistry
import java.net.URLClassLoader
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit
import java.util.function.Supplier
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite
import scala.collection.mutable.ListBuffer
import scala.jdk.CollectionConverters.*

class ServerRegistryTest extends AnyFunSuite with BeforeAndAfterEach:
  private val started = ListBuffer.empty[Process]
  private val keys = ListBuffer.empty[String]

  private def sleeper(): Process =
    val p = new ProcessBuilder("sleep", "600").start()
    started += p
    p

  private def newKey(): String =
    val k = "test-" + java.util.UUID.randomUUID()
    keys += k
    k

  override def afterEach(): Unit =
    keys.foreach: k =>
      ServerRegistry.release("a", k)
      ServerRegistry.release("b", k)
    keys.clear()
    started.foreach(_.destroyForcibly())
    started.clear()

  private class Counting extends Supplier[ServerLauncher.Launched]:
    var count = 0
    override def get(): ServerLauncher.Launched =
      count += 1
      new ServerLauncher.Launched(sleeper(), 4000 + count, Path.of("log"))

  test("registry shares one process per key"):
    val key = newKey()
    val s = new Counting
    val l1 = ServerRegistry.acquire("a", key, s)
    val l2 = ServerRegistry.acquire("b", key, s)
    assert(s.count == 1)
    assert(l1.process().eq(l2.process()))
    ServerRegistry.release("a", key)
    assert(l1.process().isAlive)
    ServerRegistry.release("b", key)
    l1.process().waitFor(5, TimeUnit.SECONDS)
    assert(!l1.process().isAlive)
    assert(ServerRegistry.portOf(key) == -1)
    ServerRegistry.release("b", key) // idempotent

  test("registry relaunches dead server"):
    val key = newKey()
    val s = new Counting
    val l1 = ServerRegistry.acquire("a", key, s)
    l1.process().destroyForcibly().waitFor()
    assert(ServerRegistry.portOf(key) == -1)
    val l2 = ServerRegistry.acquire("a", key, s)
    assert(s.count == 2)
    assert(l2.process().isAlive)

  test("registry does not register when the supplier throws"):
    val key = newKey()
    intercept[IllegalStateException](
      ServerRegistry.acquire("a", key, () => throw new IllegalStateException("x"))
    )
    assert(ServerRegistry.portOf(key) == -1)

  test("registry survives a different class loader"):
    val key = newKey()
    val l = ServerRegistry.acquire("a", key, new Counting)
    val url = classOf[ServerRegistry].getProtectionDomain.getCodeSource.getLocation
    val loader = new URLClassLoader(Array(url), ClassLoader.getPlatformClassLoader)
    try
      val other = loader.loadClass("decision.ServerRegistry")
      assert(other.ne(classOf[ServerRegistry]))
      val port = other.getMethod("portOf", classOf[String]).invoke(null, key)
      assert(port == Integer.valueOf(l.port()))
    finally loader.close()

  test("cleanOrphans reports an unreadable pids file with the decision prefix"):
    val dir = Files.createTempDirectory("orphans")
    val e = intercept[java.io.IOException](ServerRegistry.cleanOrphans(dir, _ => true))
    assert(e.getMessage.startsWith("decision: "))

  private def startOf(p: Process): Long = p.info().startInstant().get().toEpochMilli

  private def isSleep(h: ProcessHandle): Boolean = h.info().command().orElse("").endsWith("sleep")

  private def deadProcess(): Process =
    val dead = new ProcessBuilder("true").start()
    dead.waitFor()
    dead

  test("cleanOrphans kills orphaned servers whose start instant matches and keeps live ones"):
    val dir = Files.createTempDirectory("orphans")
    val orphan = sleeper()
    val owned = sleeper()
    val dead = deadProcess()
    val me = ProcessHandle.current().pid()
    val pids = dir.resolve("servers.pids")
    Files.writeString(
      pids,
      s"${orphan.pid()} ${dead.pid()} ${startOf(orphan)}\n" +
        s"${owned.pid()} $me ${startOf(owned)}\n${dead.pid()} $me 12345\n"
    )
    ServerRegistry.cleanOrphans(pids, isSleep)
    assert(orphan.waitFor(5, TimeUnit.SECONDS))
    assert(owned.isAlive)
    assert(Files.readAllLines(pids).asScala.toList == List(s"${owned.pid()} $me ${startOf(owned)}"))

  test("cleanOrphans does not kill a reused PID whose start instant differs"):
    val dir = Files.createTempDirectory("orphans")
    val other = sleeper()
    val dead = deadProcess()
    val pids = dir.resolve("servers.pids")
    Files.writeString(pids, s"${other.pid()} ${dead.pid()} ${startOf(other) - 5000}\n")
    ServerRegistry.cleanOrphans(pids, _ => true)
    assert(other.isAlive)
    assert(Files.readAllLines(pids).isEmpty)

  test("cleanOrphans never kills a server recorded without a start instant"):
    val dir = Files.createTempDirectory("orphans")
    val other = sleeper()
    val other2 = sleeper()
    val dead = deadProcess()
    val pids = dir.resolve("servers.pids")
    Files.writeString(pids, s"${other.pid()} ${dead.pid()}\n${other2.pid()} ${dead.pid()} -\n")
    ServerRegistry.cleanOrphans(pids, _ => true)
    assert(other.isAlive && other2.isAlive)
    assert(Files.readAllLines(pids).isEmpty)

  test("cleanOrphans keeps old two-field lines with a live owner"):
    val dir = Files.createTempDirectory("orphans")
    val owned = sleeper()
    val me = ProcessHandle.current().pid()
    val pids = dir.resolve("servers.pids")
    Files.writeString(pids, s"${owned.pid()} $me\n")
    ServerRegistry.cleanOrphans(pids, _ => true)
    assert(owned.isAlive)
    assert(Files.readAllLines(pids).asScala.toList == List(s"${owned.pid()} $me"))

  test("cleanOrphans never kills a PID that also has a live-owner line"):
    val dir = Files.createTempDirectory("orphans")
    val shared = sleeper()
    val dead = deadProcess()
    val me = ProcessHandle.current().pid()
    val pids = dir.resolve("servers.pids")
    Files.writeString(
      pids,
      s"${shared.pid()} ${dead.pid()} ${startOf(shared)}\n${shared.pid()} $me ${startOf(shared)}\n"
    )
    ServerRegistry.cleanOrphans(pids, _ => true)
    assert(shared.isAlive)
    assert(Files.readAllLines(pids).asScala.toList == List(s"${shared.pid()} $me ${startOf(shared)}"))

  test("cleanOrphans does not kill when the predicate rejects the process"):
    val dir = Files.createTempDirectory("orphans")
    val other = sleeper()
    val dead = deadProcess()
    val pids = dir.resolve("servers.pids")
    Files.writeString(pids, s"${other.pid()} ${dead.pid()} ${startOf(other)}\n")
    ServerRegistry.cleanOrphans(pids, _ => false)
    assert(other.isAlive)

  test("release of the last user removes the pids line and deletes the log"):
    val dir = Files.createTempDirectory("orphans")
    val pids = dir.resolve("servers.pids")
    val log = dir.resolve("server.log")
    Files.writeString(log, "hello\n")
    val key = newKey()
    val me = ProcessHandle.current().pid()
    val l = ServerRegistry.acquire(
      "a",
      key,
      () =>
        val p = sleeper()
        Files.writeString(pids, s"${p.pid()} $me ${startOf(p)}\n999999999 $me -\n")
        new ServerLauncher.Launched(p, 4001, log, pids)
    )
    ServerRegistry.acquire("b", key, () => fail("already running"))
    ServerRegistry.release("a", key)
    assert(Files.exists(log))
    assert(Files.readAllLines(pids).size == 2)
    ServerRegistry.release("b", key)
    assert(!Files.exists(log))
    assert(Files.readAllLines(pids).asScala.toList == List(s"999999999 $me -"))
    assert(!l.process().isAlive)
