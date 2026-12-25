package decision;

import java.awt.image.BufferedImage;
import java.lang.reflect.InvocationTargetException;
import java.util.concurrent.atomic.AtomicReference;
import javax.swing.SwingUtilities;
import org.nlogo.api.ExtensionException;
import org.nlogo.api.Perspective;
import org.nlogo.api.RendererInterface;
import org.nlogo.api.ViewSettings;
import org.nlogo.api.Workspace;
import org.nlogo.api.WorkspaceContext;
import org.nlogo.api.World;
import org.nlogo.api.World3D;

/**
 * Renders the whole view with NetLogo's renderer at the extension's own scale, so that the picture
 * does not depend on the view's patch size, on follow or watch, or on whether NetLogo runs with its
 * GUI. Uses the workspace's {@code renderer()}, which is not part of the extension API.
 */
public final class ViewCapture {
  private ViewCapture() {}

  /** The view settings of {@code workspace} with another scale and the plain observer's view. */
  private record Settings(Workspace workspace, double scale) implements ViewSettings {
    @Override
    public int fontSize() {
      return workspace.fontSize();
    }

    @Override
    public double patchSize() {
      return scale;
    }

    @Override
    public double viewWidth() {
      return workspace.world().worldWidth();
    }

    @Override
    public double viewHeight() {
      return workspace.world().worldHeight();
    }

    @Override
    public Perspective perspective() {
      return Perspective.Observe$.MODULE$;
    }

    @Override
    public double viewOffsetX() {
      return 0;
    }

    @Override
    public double viewOffsetY() {
      return 0;
    }

    @Override
    public boolean drawSpotlight() {
      return false;
    }

    @Override
    public boolean renderPerspective() {
      return false;
    }

    @Override
    public WorkspaceContext workspaceContext() {
      return workspace.workspaceContext();
    }
  }

  /**
   * A picture of the whole world at {@code scale} pixels per patch. With the GUI the render runs on
   * the event thread, like NetLogo's own view export, because the renderer's shape cache is set to
   * the scale for the render and back to the view's patch size after it.
   */
  public static BufferedImage render(Workspace workspace, int scale) throws ExtensionException {
    World world = workspace.world();
    if (world instanceof World3D) {
      throw new ExtensionException("decision: snapshots need the 2D view.");
    }
    RendererInterface renderer;
    try {
      renderer = (RendererInterface) workspace.getClass().getMethod("renderer").invoke(workspace);
    } catch (ReflectiveOperationException | ClassCastException e) {
      throw new ExtensionException("decision: this NetLogo has no renderer for snapshots.", e);
    }
    if (renderer == null) {
      throw new ExtensionException("decision: this NetLogo has no renderer for snapshots.");
    }
    ViewSettings settings = new Settings(workspace, scale);
    if (!workspace.workspaceContext().workspaceGUI() || SwingUtilities.isEventDispatchThread()) {
      return paint(renderer, settings, workspace.patchSize());
    }
    AtomicReference<BufferedImage> image = new AtomicReference<>();
    try {
      SwingUtilities.invokeAndWait(
          () -> image.set(paint(renderer, settings, workspace.patchSize())));
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new ExtensionException("decision: interrupted while capturing the view.", e);
    } catch (InvocationTargetException e) {
      throw new ExtensionException("decision: cannot capture the view: " + e.getCause(), e);
    }
    return image.get();
  }

  private static BufferedImage paint(
      RendererInterface renderer, ViewSettings settings, double viewPatchSize) {
    renderer.resetCache(settings.patchSize());
    try {
      return renderer.exportView(settings);
    } finally {
      renderer.resetCache(viewPatchSize);
    }
  }
}
