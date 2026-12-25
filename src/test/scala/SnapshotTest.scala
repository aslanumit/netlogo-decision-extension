import decision.Snapshot
import java.awt.image.BufferedImage
import java.io.ByteArrayInputStream
import javax.imageio.ImageIO
import org.scalatest.funsuite.AnyFunSuite

/**
 * The view here is 5 x 5 patches of 10 pixels. Patch (column c, row r from the top) has the colour
 * rgb(40 * (c + 1), 40 * (r + 1), 7), so every patch is told apart by its colour.
 */
class SnapshotTest extends AnyFunSuite:
  private val Scale = 10
  private val Patches = 5

  private def colour(c: Int, r: Int): Int = (40 * (c + 1) << 16) | (40 * (r + 1) << 8) | 7

  private val view: BufferedImage =
    val im = new BufferedImage(Patches * Scale, Patches * Scale, BufferedImage.TYPE_INT_ARGB)
    for x <- 0 until Patches * Scale; y <- 0 until Patches * Scale do
      im.setRGB(x, y, 0xFF000000 | colour(x / Scale, y / Scale))
    im

  private def rgb(im: BufferedImage, x: Int, y: Int): Int = im.getRGB(x, y) & 0xFFFFFF

  /** The middle pixel of the patch at (dc, dr) patches from the centre of a 3-patch crop. */
  private def at(im: BufferedImage, dc: Int, dr: Int): Int =
    rgb(im, (1 + dc) * Scale + Scale / 2, (1 + dr) * Scale + Scale / 2)

  /** A 3 x 3 patch crop around the middle of patch (c, r), with a mask wider than the crop. */
  private def crop3(c: Int, r: Int, heading: Double, wrap: Boolean = true): BufferedImage =
    Snapshot.crop(view, (c + 0.5) * Scale, (r + 0.5) * Scale, heading, 3 * Scale, 100, wrap, wrap)

  test("an upright crop at a patch centre copies the pixels"):
    val im = crop3(2, 2, 0)
    assert(im.getWidth == 30 && im.getHeight == 30)
    for x <- 0 until 30; y <- 0 until 30 do
      assert(rgb(im, x, y) == colour(1 + x / Scale, 1 + y / Scale), s"at $x,$y")

  test("heading 90 puts what was to the right at the top"):
    val im = crop3(2, 2, 90)
    assert(at(im, 0, 0) == colour(2, 2))
    assert(at(im, 0, -1) == colour(3, 2)) // up in the crop: the patch to the right in the view
    assert(at(im, 1, 0) == colour(2, 3))  // right in the crop: the patch below in the view
    assert(at(im, 0, 1) == colour(1, 2))
    assert(at(im, -1, 0) == colour(2, 1))

  test("heading 180 turns the crop upside down"):
    val im = crop3(2, 2, 180)
    assert(at(im, 0, -1) == colour(2, 3))
    assert(at(im, 1, 0) == colour(1, 2))

  test("the crop wraps at the edges, without a seam"):
    val im = crop3(0, 0, 0)
    assert(at(im, -1, 0) == colour(4, 0))
    assert(at(im, 0, -1) == colour(0, 4))
    assert(at(im, -1, -1) == colour(4, 4))
    // the pixels on both sides of the wrapped edge are plain patch colours
    assert(rgb(im, Scale - 1, 15) == colour(4, 0) && rgb(im, Scale, 15) == colour(0, 0))
    val turned = crop3(0, 0, 45)
    for x <- 0 until 30; y <- 0 until 30 do
      val p = rgb(turned, x, y)
      assert((p & 0xFF) == 7, s"black or blended-with-black pixel at $x,$y") // blue stays 7

  test("without wrapping, what lies outside the world is black"):
    val im = crop3(0, 0, 0, wrap = false)
    assert(at(im, -1, 0) == 0 && at(im, 0, -1) == 0 && at(im, -1, -1) == 0)
    assert(at(im, 0, 0) == colour(0, 0) && at(im, 1, 1) == colour(1, 1))

  test("pixels beyond the mask radius are black"):
    val im = Snapshot.crop(view, 25, 25, 0, 30, 10, true, true)
    assert(rgb(im, 15, 15) == colour(2, 2))
    assert(rgb(im, 15, 7) == colour(2, 1)) // 8 pixels above the centre: inside
    assert(rgb(im, 0, 0) == 0 && rgb(im, 29, 29) == 0 && rgb(im, 15, 2) == 0)

  test("a position between patch centres shifts the crop"):
    val im = Snapshot.crop(view, 30, 25, 0, 30, 100, true, true) // on the edge of patches 2 and 3
    assert(rgb(im, 14, 15) == colour(2, 2) && rgb(im, 15, 15) == colour(3, 2))

  test("png gives an RGB picture of the same pixels"):
    val im = crop3(2, 2, 0)
    val back = ImageIO.read(new ByteArrayInputStream(Snapshot.png(im)))
    assert(back.getWidth == 30 && back.getHeight == 30 && !back.getColorModel.hasAlpha)
    for x <- 0 until 30; y <- 0 until 30 do assert(rgb(back, x, y) == rgb(im, x, y))
