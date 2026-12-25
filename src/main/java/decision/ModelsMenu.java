package decision;

import java.awt.event.ActionEvent;
import javax.swing.AbstractAction;
import javax.swing.SwingUtilities;
import org.nlogo.api.ExtensionManager;
import org.nlogo.api.WorkspaceContext;
import org.nlogo.app.App;
import org.nlogo.swing.UserAction;

/**
 * The Tools -> Decision Models menu item, in GUI workspaces only.
 *
 * <p>There is no extension API for menus. This class uses internal NetLogo classes ({@code
 * App.app()}, {@code TabManager.offerAction}, {@code UserAction.MenuAction}) that the extension API
 * version does not cover. {@code offerAction} adds the item to the main window's Tools menu and to
 * the Tools menu of the separate Code window. {@link MenuRegistry} keeps one item per JVM. Any
 * failure here is printed and otherwise ignored, so the model and the primitives keep working.
 */
public final class ModelsMenu {
  static final String LABEL = "Decision Models";
  private static final String GROUP = "decision.models";

  private ModelsMenu() {}

  /** True only for GUI workspaces: not headless runs, BehaviorSpace runs or headless children. */
  public static boolean shouldInstall(WorkspaceContext context) {
    return context.workspaceGUI();
  }

  /** Records this workspace's menu action; the first GUI workspace's action is offered. */
  public static void install(ExtensionManager manager, String workspaceId) {
    try {
      if (!shouldInstall(manager.workspaceContext()) || App.app() == null) {
        return;
      }
      MenuRegistry.attach(workspaceId, new OpenAction(), a -> onSwing(new Offer(a)));
    } catch (RuntimeException | LinkageError e) {
      System.err.println("decision: cannot add the Decision Models menu item: " + e);
    }
  }

  /** Forgets this workspace; if its action was offered, revokes it and offers the next one. */
  public static void uninstall(String workspaceId) {
    try {
      MenuRegistry.detach(
          workspaceId, a -> onSwing(new Offer(a)), a -> onSwing(new Revoke((OpenAction) a)));
    } catch (RuntimeException | LinkageError e) {
      System.err.println("decision: cannot remove the Decision Models menu item: " + e);
    }
  }

  /**
   * Queues menu work on the Swing thread in call order. The work is a {@link Runnable} created
   * before this returns, so nothing has to load from this extension's class loader after unload.
   */
  private static void onSwing(Runnable work) {
    SwingUtilities.invokeLater(work);
  }

  /** Opens (or rescans and raises) this workspace's Decision Models window. */
  static final class OpenAction extends AbstractAction implements UserAction.MenuAction {
    private ModelsWindow window;

    OpenAction() {
      super(LABEL);
      putValue(UserAction.ActionCategoryKey(), UserAction.ToolsCategory());
      putValue(UserAction.ActionGroupKey(), GROUP);
    }

    @Override
    public void actionPerformed(ActionEvent e) {
      if (window == null) {
        window = new ModelsWindow(App.app().frame());
      }
      window.showModels();
    }

    void closeWindow() {
      if (window != null) {
        window.shutDown();
        window = null;
      }
    }
  }

  private static final class Offer implements Runnable {
    private final Object action;

    Offer(Object action) {
      this.action = action;
    }

    @Override
    public void run() {
      try {
        App.app().tabManager().offerAction((UserAction.MenuAction) action);
      } catch (RuntimeException | LinkageError e) {
        System.err.println("decision: cannot add the Decision Models menu item: " + e);
      }
    }
  }

  private static final class Revoke implements Runnable {
    private final OpenAction action;

    Revoke(OpenAction action) {
      this.action = action;
    }

    @Override
    public void run() {
      try {
        action.closeWindow();
        App.app().tabManager().revokeAction(action);
      } catch (RuntimeException | LinkageError e) {
        System.err.println("decision: cannot remove the Decision Models menu item: " + e);
      }
    }
  }
}
