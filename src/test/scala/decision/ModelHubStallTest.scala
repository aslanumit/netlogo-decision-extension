package decision

import com.eclipsesource.json.JsonArray
import com.eclipsesource.json.JsonObject
import com.sun.net.httpserver.HttpServer
import java.io.IOException
import java.net.InetSocketAddress
import java.net.URI
import java.nio.file.Files
import java.nio.file.Path
import java.time.Duration
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference
import org.scalatest.funsuite.AnyFunSuite
import scala.jdk.CollectionConverters.*

/** Stalled connections (package `decision` to reach the timeout overloads). */
class ModelHubStallTest extends AnyFunSuite:
  private val C1 = "c" * 40
  private val Oid = "d" * 64
  private val Size = 400000L

  /** A server that answers /api/models after `headerDelay`, and serves 200 KB of the file, then stalls. */
  private class StallingHub(headerDelayMillis: Long):
    val release = CountDownLatch(1)
    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
    server.setExecutor(java.util.concurrent.Executors.newCachedThreadPool(r =>
      val t = Thread(r); t.setDaemon(true); t
    ))
    server.createContext(
      "/",
      ex =>
        if ex.getRequestURI.getPath.startsWith("/api/") then
          release.await(headerDelayMillis, TimeUnit.MILLISECONDS)
          val body = "[]".getBytes
          ex.sendResponseHeaders(200, body.length.toLong)
          ex.getResponseBody.write(body)
          ex.close()
        else
          ex.sendResponseHeaders(200, Size)
          ex.getResponseBody.write(new Array[Byte](200000))
          ex.getResponseBody.flush()
          release.await(20, TimeUnit.SECONDS)
          ex.close()
    )
    server.start()
    def base: URI = URI.create("http://127.0.0.1:" + server.getAddress.getPort + "/")
    def stop(): Unit =
      release.countDown()
      server.stop(0)

  private val model =
    val f = ModelHub.RemoteFile("X-Q8_0.gguf", Oid, Size, true)
    ModelHub.Remote("o/r", C1, "o/r:Q8_0", java.util.List.of(f), Size, java.util.List.of(f))

  private def partFiles(cache: Path): List[String] =
    val blobs = cache.resolve("models--o--r").resolve("blobs")
    if !Files.isDirectory(blobs) then Nil
    else Files.list(blobs).iterator().asScala.map(_.getFileName.toString).toList

  test("an interrupted stalled download returns false and leaves nothing"):
    val hub = StallingHub(0)
    try
      val cache = Files.createTempDirectory("stall cache")
      val started = CountDownLatch(1)
      val result = AtomicReference[Any]()
      val t = Thread(() =>
        try
          result.set(ModelHub.download(hub.base, cache, model, (_, _) => started.countDown(), () => false))
        catch case e: Throwable => result.set(e)
      )
      t.start()
      assert(started.await(10, TimeUnit.SECONDS))
      t.interrupt()
      t.join(5000)
      assert(!t.isAlive)
      assert(result.get == false)
      assert(partFiles(cache) == Nil)
    finally hub.stop()

  test("a listing gives up when the server does not answer"):
    val hub = StallingHub(20000)
    try
      val start = System.nanoTime()
      val e = intercept[IOException](ModelHub.find(
        hub.base,
        java.util.List.of(ModelHub.Curated("T", "M", "A", "o/r", "BF16", 1L, java.util.List.of())),
        Duration.ofMillis(300)
      ))
      assert(e.getMessage.startsWith("decision: cannot reach 127.0.0.1: "))
      assert((System.nanoTime() - start) / 1000000 < 5000)
    finally hub.stop()
