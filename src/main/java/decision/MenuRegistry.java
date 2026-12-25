package decision;

import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Consumer;

/**
 * JVM-wide record of the workspaces that want the Tools -> Decision Models menu item, so that the
 * menu shows one item however many workspaces load the extension.
 *
 * <p>NetLogo gives each workspace its own extension class loader, so static fields are not shared.
 * Like {@link ServerRegistry}, the state lives in {@link System#getProperties()} and holds JDK
 * types only: a map from workspace id to that workspace's menu action, in attach order. The first
 * entry's action is the one offered to NetLogo.
 */
public final class MenuRegistry {
  static final String KEY = "decision.extension.menu.v1";

  private MenuRegistry() {}

  @SuppressWarnings("unchecked")
  private static Map<String, Object> map() {
    return (Map<String, Object>)
        System.getProperties().computeIfAbsent(KEY, k -> new LinkedHashMap<String, Object>());
  }

  /**
   * Records {@code action} for {@code workspaceId}; if no other workspace is recorded, passes it to
   * {@code offer}. A workspace already recorded is ignored.
   */
  public static void attach(String workspaceId, Object action, Consumer<Object> offer) {
    Map<String, Object> m = map();
    synchronized (m) {
      if (m.containsKey(workspaceId)) {
        return;
      }
      m.put(workspaceId, action);
      if (m.size() == 1) {
        offer.accept(action);
      }
    }
  }

  /**
   * Forgets {@code workspaceId}. If its action was the offered one, passes it to {@code revoke} and
   * then offers the next recorded workspace's action, if any. An unknown id is ignored.
   */
  public static void detach(String workspaceId, Consumer<Object> offer, Consumer<Object> revoke) {
    Map<String, Object> m = map();
    synchronized (m) {
      if (!m.containsKey(workspaceId)) {
        return;
      }
      Iterator<Map.Entry<String, Object>> it = m.entrySet().iterator();
      boolean wasOffered = it.next().getKey().equals(workspaceId);
      Object action = m.remove(workspaceId);
      if (wasOffered) {
        revoke.accept(action);
        if (!m.isEmpty()) {
          offer.accept(m.values().iterator().next());
        }
      }
    }
  }
}
