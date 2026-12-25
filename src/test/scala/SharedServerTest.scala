import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit
import org.nlogo.core.LogoList
import org.nlogo.headless.HeadlessWorkspace
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite
import scala.jdk.CollectionConverters.*

/**
 * Two workspaces in this JVM open src/test/resources/shared.nlogox, whose setup selects
 * "fake/model" with target/fake-llama-server-shared. That script and its PID directory are this
 * suite's own, so language tests running at the same time (with their own fake) don't interfere.
 * The extension is found like in the language tests: NetLogo's extensions directory, which the
 * build plugin fills before tests run.
 */
class SharedServerTest extends AnyFunSuite with BeforeAndAfterAll:
  private val (_, pidDir) = Tests.writeFakeServer("fake-llama-server-shared", "fake-pids-shared")
  private val model = Path.of("src/test/resources/shared.nlogox").toAbsolutePath.toString

  private var ws1: HeadlessWorkspace = null
  private var ws2: HeadlessWorkspace = null
  private var disposed = false

  /** PIDs of the fake servers started for this suite (one file per started process). */
  private def pids(): Set[Long] =
    val files = Files.list(pidDir)
    try files.iterator.asScala.map(_.getFileName.toString.toLong).toSet
    finally files.close()

  /** Waits until at least n fakes have written their PID file, then a little longer. */
  private def settledPids(n: Int): Set[Long] =
    val deadline = System.nanoTime + TimeUnit.SECONDS.toNanos(10)
    while pids().size < n && System.nanoTime - deadline < 0 do Thread.sleep(20)
    Thread.sleep(200) // the fake writes its PID file just after it starts answering /health
    pids()

  private def alive(pid: Long): Boolean =
    ProcessHandle.of(pid).map(_.isAlive).orElse(false)

  private def open(): HeadlessWorkspace =
    val ws = HeadlessWorkspace.newInstance
    ws.open(model)
    ws

  private def probabilities(ws: HeadlessWorkspace): List[Double] =
    ws.report("""[decision:probabilities ["A" "B" "C"]] of turtle 0""")
      .asInstanceOf[LogoList]
      .toList
      .map(_.asInstanceOf[Double])

  private def assertFakeProbabilities(ws: HeadlessWorkspace): Unit =
    val p = probabilities(ws)
    assert(p.size == 3)
    p.zip(List(1.0 / 6, 2.0 / 6, 3.0 / 6)).foreach((a, b) => assert(math.abs(a - b) < 1e-12))

  private def disposeAll(): Unit =
    if !disposed then
      disposed = true
      try if ws1 != null then ws1.dispose()
      finally if ws2 != null then ws2.dispose()

  override def beforeAll(): Unit =
    try
      ws1 = open()
      ws2 = open()
    catch
      case e: Throwable =>
        afterAll() // ScalaTest skips afterAll when beforeAll throws
        throw e

  override def afterAll(): Unit =
    try disposeAll()
    finally pids().foreach(pid => ProcessHandle.of(pid).ifPresent(_.destroyForcibly()))

  test("two workspaces share one server"):
    ws1.command("setup")
    ws2.command("setup")
    assert(settledPids(1).size == 1)
    assertFakeProbabilities(ws1)
    assertFakeProbabilities(ws2)

  test("select-model with the same model again is a no-op"):
    // A separate workspace is the only user of its own model, so a select-model that released and
    // relaunched would stop that server and start a new one with a new PID.
    val before = pids()
    val solo = open()
    try
      solo.command("""decision:set-server-path "../../../target/fake-llama-server-shared"""")
      solo.command("""decision:select-model "fake/solo"""")
      val started = settledPids(before.size + 1) -- before
      assert(started.size == 1)
      solo.command("""decision:select-model "fake/solo"""")
      assert(settledPids(before.size + 1) -- before == started)
      assert(started.forall(alive))
    finally
      solo.dispose()
      (pids() -- before).foreach(pid => Files.deleteIfExists(pidDir.resolve(pid.toString)))
    assert(pids() == before)

  test("each workspace keeps its own context"):
    ws1.command("""decision:context "one"""")
    ws2.command("""decision:context "two"""")
    assert(ws1.report("[decision:prompt] of turtle 0") == "one\nAnswer:")
    assert(ws2.report("[decision:prompt] of turtle 0") == "two\nAnswer:")

  test("a killed server gives an error and the next select-model starts a new one"):
    val first = pids()
    assert(first.size == 1)
    val handle = ProcessHandle.of(first.head).orElseThrow()
    handle.destroyForcibly()
    handle.onExit().get(10, TimeUnit.SECONDS)
    val e = intercept[Exception](ws1.report("""[decision:pick ["A" "B"]] of turtle 0"""))
    assert(e.getMessage.contains("decision: llama-server stopped unexpectedly"))
    assert(e.getMessage.contains("FakeLlamaServer listening on port")) // the log tail
    ws1.command("""decision:select-model "fake/model"""")
    assert(settledPids(2).size == 2)
    assertFakeProbabilities(ws1)
    // workspace 2 still holds the dead server; selecting again joins workspace 1's new one
    ws2.command("""decision:select-model "fake/model"""")
    assert(settledPids(2).size == 2)
    assertFakeProbabilities(ws2)

  test("disposing both workspaces stops the server"):
    val started = pids()
    assert(started.size == 2)
    disposeAll()
    started.foreach(pid => assert(!alive(pid), s"fake server $pid still alive"))
