package decision;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.AffineTransform;
import java.awt.geom.Ellipse2D;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.Iterator;
import javax.imageio.ImageIO;
import javax.imageio.ImageWriter;
import javax.imageio.stream.MemoryCacheImageOutputStream;

/**
 * A turtle's snapshot: a square cut out of a picture of the whole view, turned so that the turtle's
 * heading points up, and black outside a circle. JDK types only.
 */
public final class Snapshot {
  private Snapshot() {}

  /**
   * Cuts a {@code side} x {@code side} picture out of {@code view}.
   *
   * @param view the whole world, drawn without gaps (one pixel block per patch)
   * @param centerX the turtle's place in {@code view}, in pixels from the left edge
   * @param centerY the turtle's place in {@code view}, in pixels from the top edge
   * @param heading NetLogo heading in degrees (0 is up, 90 is right); it points up in the result
   * @param side width and height of the result in pixels
   * @param maskRadius pixels farther than this from the centre of the result are black
   * @param wrapX whether the picture continues on the other side at the left and right edges
   * @param wrapY whether the picture continues on the other side at the top and bottom edges
   */
  public static BufferedImage crop(
      BufferedImage view,
      double centerX,
      double centerY,
      double heading,
      int side,
      double maskRadius,
      boolean wrapX,
      boolean wrapY) {
    int width = view.getWidth();
    int height = view.getHeight();
    // An upright copy of the surroundings, large enough for any rotation. Copying whole pixels
    // keeps the wrapped edges seamless before the one interpolated step below.
    int reach = (int) Math.ceil(side * Math.sqrt(2) / 2) + 2;
    int left = (int) Math.floor(centerX) - reach;
    int top = (int) Math.floor(centerY) - reach;
    int size = 2 * reach + 1;
    BufferedImage around = new BufferedImage(size, size, BufferedImage.TYPE_INT_RGB);
    Graphics2D g = around.createGraphics();
    try {
      g.setColor(Color.BLACK);
      g.fillRect(0, 0, size, size);
      for (int tx = wrapX ? -tiles(reach, width) : 0;
          tx <= (wrapX ? tiles(reach, width) : 0);
          tx++) {
        for (int ty = wrapY ? -tiles(reach, height) : 0;
            ty <= (wrapY ? tiles(reach, height) : 0);
            ty++) {
          g.drawImage(view, tx * width - left, ty * height - top, null);
        }
      }
    } finally {
      g.dispose();
    }

    BufferedImage out = new BufferedImage(side, side, BufferedImage.TYPE_INT_RGB);
    g = out.createGraphics();
    try {
      g.setColor(Color.BLACK);
      g.fillRect(0, 0, side, side);
      double mid = side / 2.0;
      g.setClip(
          new Ellipse2D.Double(mid - maskRadius, mid - maskRadius, 2 * maskRadius, 2 * maskRadius));
      g.setRenderingHint(
          RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
      AffineTransform t = new AffineTransform();
      t.translate(mid, mid);
      t.rotate(Math.toRadians(-heading));
      t.translate(-(centerX - left), -(centerY - top));
      g.drawImage(around, t, null);
    } finally {
      g.dispose();
    }
    return out;
  }

  /** How many copies of a picture of {@code length} pixels are needed on each side. */
  private static int tiles(int reach, int length) {
    return (reach + length) / length;
  }

  /** The picture as PNG bytes. */
  public static byte[] png(BufferedImage image) throws IOException {
    Iterator<ImageWriter> writers = ImageIO.getImageWritersByFormatName("png");
    if (!writers.hasNext()) {
      throw new IOException("decision: this Java has no PNG writer.");
    }
    ImageWriter writer = writers.next();
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (MemoryCacheImageOutputStream out = new MemoryCacheImageOutputStream(bytes)) {
      writer.setOutput(out);
      writer.write(image);
    } finally {
      writer.dispose();
    }
    return bytes.toByteArray();
  }
}
