import java.awt.image.BufferedImage
import java.nio.file.Files
import java.nio.file.Path
import javax.imageio.ImageIO
import org.nlogo.headless.HeadlessWorkspace
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

/**
 * capture-view, look and export-look in a real headless workspace: a 5 x 5 world at 10 pixels per
 * patch, in which the patch at (pxcor, pycor) has the colour rgb(40 * (pxcor + 3),
 * 40 * (3 - pycor), 7). The turtles are hidden unless a test shows one.
 */
class SnapshotViewTest extends AnyFunSuite with BeforeAndAfterAll:
  private var ws: HeadlessWorkspace = null
  private val dir = Files.createDirectories(Path.of("target", "snapshot-view-test").toAbsolutePath)

  override def beforeAll(): Unit =
    ws = HeadlessWorkspace.newInstance
    ws.initForTesting(-2, 2, -2, 2, "extensions [decision]")
    ws.command("decision:set-snapshot-scale 10")
    ws.command("ask patches [ set pcolor rgb (40 * (pxcor + 3)) (40 * (3 - pycor)) 7 ]")

  override def afterAll(): Unit =
    if ws != null then ws.dispose()

  private def colour(pxcor: Int, pycor: Int): Int =
    (40 * (pxcor + 3) << 16) | (40 * (3 - pycor) << 8) | 7

  /** A hidden turtle at the place looks with the radius; its snapshot is read back from a file. */
  private def look(x: Double, y: Double, heading: Double, radius: Double, show: Boolean = false): BufferedImage =
    val file = dir.resolve("look.png")
    Files.deleteIfExists(file)
    ws.command("clear-turtles")
    ws.command(s"crt 1 [ setxy $x $y set heading $heading set color red set hidden? ${!show} ]")
    ws.command("decision:capture-view")
    ws.command(s"""ask turtle 0 [ decision:look $radius decision:export-look "$file" ]""")
    ImageIO.read(file.toFile)

  private def rgb(im: BufferedImage, x: Int, y: Int): Int = im.getRGB(x, y) & 0xFFFFFF

  /** The middle pixel of the patch at (dc, dr) patches right of and below the centre. */
  private def at(im: BufferedImage, dc: Int, dr: Int): Int =
    val mid = im.getWidth / 2
    rgb(im, mid + dc * 10, mid + dr * 10)

  test("an upright snapshot shows the patches around the turtle"):
    val im = look(0, 0, 0, 2)
    assert(im.getWidth == 50 && im.getHeight == 50)
    assert(at(im, 0, 0) == colour(0, 0))
    assert(at(im, 1, 0) == colour(1, 0))
    assert(at(im, 0, -1) == colour(0, 1)) // up in the picture is a higher pycor
    assert(at(im, -2, 0) == colour(-2, 0))
    assert(at(im, 0, 2) == colour(0, -2))

  test("the heading points up"):
    val im = look(0, 0, 90, 2)
    assert(at(im, 0, -1) == colour(1, 0))  // ahead (east) is up
    assert(at(im, 1, 0) == colour(0, -1))  // the turtle's right (south) is right
    assert(at(im, 0, 2) == colour(-2, 0))

  test("a north-up snapshot ignores the heading"):
    ws.command("decision:set-snapshot-orientation \"north-up\"")
    try
      val im = look(0, 0, 90, 2)
      assert(at(im, 0, -1) == colour(0, 1)) // north is up, although the turtle faces east
      assert(at(im, 1, 0) == colour(1, 0))
      assert(at(im, 0, 2) == colour(0, -2))
      assert(rgb(im, 0, 0) == 0) // the mask is still a disc
    finally ws.command("decision:set-snapshot-orientation \"heading-up\"")

  test("the world wraps in the snapshot"):
    val im = look(-2, 2, 0, 1)
    assert(im.getWidth == 30)
    assert(at(im, -1, 0) == colour(2, 2))
    assert(at(im, 0, -1) == colour(-2, -2))

  test("pixels beyond the radius plus half a patch are black"):
    val im = look(0, 0, 0, 1)
    assert(rgb(im, 0, 0) == 0 && rgb(im, 29, 29) == 0) // corners: 21 pixels from the centre
    assert(rgb(im, 15, 1) == colour(0, 1))             // 14 pixels above the centre

  test("the turtle itself is drawn at the centre"):
    val hidden = look(0, 0, 0, 1)
    val shown = look(0, 0, 0, 1, show = true)
    assert(at(hidden, 0, 0) == colour(0, 0))
    assert(at(shown, 0, 0) != colour(0, 0))
    assert(at(shown, 1, 1) == colour(1, -1)) // a turtle of size 1 stays inside its patch

  test("the same world gives the same bytes"):
    look(1, -1, 37, 2)
    val first = Files.readAllBytes(dir.resolve("look.png"))
    look(1, -1, 37, 2)
    assert(java.util.Arrays.equals(first, Files.readAllBytes(dir.resolve("look.png"))))

  test("a resized world needs a new capture"):
    ws.command("decision:capture-view")
    ws.command("resize-world -3 3 -3 3")
    ws.command("crt 1")
    val e = intercept[org.nlogo.api.LogoException](ws.command("ask turtle 0 [ decision:look 1 ]"))
    assert(e.getMessage.contains("decision: the world changed since decision:capture-view"))
