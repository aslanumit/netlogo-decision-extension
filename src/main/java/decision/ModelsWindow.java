package decision;

import java.awt.Component;
import java.awt.Desktop;
import java.awt.Frame;
import java.awt.Toolkit;
import java.awt.datatransfer.StringSelection;
import java.io.IOException;
import java.net.URI;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import javax.swing.JDialog;
import javax.swing.SwingUtilities;
import org.nlogo.swing.OptionPane;
import scala.jdk.javaapi.CollectionConverters;

/**
 * The Decision Models window: the recommended models ({@link ModelHub#CURATED}) and the other GGUF
 * models in the Hugging Face cache, drawn by {@link ModelsPanel}. Swing state is touched on the
 * Swing thread only; the lookup on huggingface.co and the downloads run on two background threads.
 */
final class ModelsWindow extends JDialog implements ModelsPanel.Listener {
  static final String TITLE = "Decision Models";
  private static final long PROGRESS_MILLIS = 200;

  private ModelsPanel panel;
  private ExecutorService fetcher;
  private ExecutorService downloader;
  private int fetchGeneration;
  private Future<?> fetchTask;
  private ModelHub.Listing listing;
  private String notice;
  private final Map<String, String> failures = new HashMap<>();
  private Download download;

  /** The running download; the flag is polled on the download thread. */
  private static final class Download {
    final ModelHub.Curated model;
    volatile boolean cancelled;
    Future<?> task;
    long done;
    long total;

    Download(ModelHub.Curated model, long total) {
      this.model = model;
      this.total = total;
    }
  }

  ModelsWindow(Frame owner) {
    super(owner, TITLE, false);
    setDefaultCloseOperation(HIDE_ON_CLOSE);
  }

  /** Rescans the cache, looks the models up in the background and shows the window. */
  void showModels() {
    listing = null;
    notice = null;
    failures.clear();
    int generation = ++fetchGeneration;
    if (fetchTask != null) {
      fetchTask.cancel(true);
    }
    fetchTask =
        fetcher()
            .submit(() -> {
              ModelHub.Listing found = null;
              String error = null;
              try {
                found = ModelHub.find(ModelHub.DEFAULT_BASE, ModelHub.CURATED);
              } catch (IOException | RuntimeException e) {
                error = e.getMessage();
              }
              ModelHub.Listing result = found;
              String failure = error;
              SwingUtilities.invokeLater(() -> fetched(generation, result, failure));
            });
    boolean visible = isVisible();
    panel = new ModelsPanel(this); // new colors, in case the theme changed
    setContentPane(panel);
    refresh();
    if (!visible) {
      pack();
      setMinimumSize(getSize());
      setLocationRelativeTo(getOwner());
    }
    setVisible(true);
    toFront();
  }

  /** Cancels a running download, closes this window and stops the threads. */
  void shutDown() {
    if (download != null) {
      download.cancelled = true;
      download = null;
    }
    if (fetcher != null) {
      fetcher.shutdownNow();
    }
    if (downloader != null) {
      downloader.shutdownNow();
    }
    dispose();
  }

  @Override
  public void download(ModelHub.Curated model) {
    ModelHub.Remote remote = listing == null ? null : listing.found().get(model.name());
    if (download != null || remote == null) {
      return;
    }
    failures.remove(model.name());
    Download running = new Download(model, remote.bytes());
    download = running;
    Path cache = ModelCache.cacheDir();
    running.task =
        downloader()
            .submit(() -> {
              long[] last = {0};
              String error = null;
              try {
                ModelHub.download(
                    ModelHub.DEFAULT_BASE,
                    cache,
                    remote,
                    (done, total) -> {
                      long now = System.currentTimeMillis();
                      if (now - last[0] >= PROGRESS_MILLIS || done == total) {
                        last[0] = now;
                        SwingUtilities.invokeLater(() -> progress(running, done, total));
                      }
                    },
                    () -> running.cancelled);
              } catch (IOException | RuntimeException e) {
                error = e.getMessage();
              }
              String failure = error;
              SwingUtilities.invokeLater(() -> ended(running, failure));
            });
    refresh();
  }

  @Override
  public void cancel() {
    if (download != null) {
      download.cancelled = true;
      download.task.cancel(true);
      refresh();
    }
  }

  @Override
  public void delete(String name, String title, long bytes) {
    if (!confirmed(this, title, bytes)) {
      return;
    }
    failures.remove(name);
    try {
      ModelCache.delete(ModelCache.cacheDir(), onlineNames(), name, ServerRegistry.runningKeys());
    } catch (IOException | RuntimeException e) {
      failures.put(name, sentence(e.getMessage()));
    }
    refresh();
  }

  /** Asks in a popup, in NetLogo's style, whether to delete a model. */
  static boolean confirmed(Component parent, String title, long bytes) {
    String question =
        "Delete "
            + title
            + " ("
            + ModelCache.formatSize(bytes)
            + ") from this computer?\n\n"
            + "Other programs that use the Hugging Face folder lose it too.";
    OptionPane popup =
        new OptionPane(
            parent,
            "Delete model",
            question,
            CollectionConverters.asScala(List.of("Delete", "Cancel")).toSeq(),
            OptionPane.Icons$.MODULE$.Warning());
    return popup.getSelectedIndex() == 0;
  }

  @Override
  public void copy(String text) {
    Toolkit.getDefaultToolkit().getSystemClipboard().setContents(new StringSelection(text), null);
  }

  @Override
  public void open(URI page) {
    try {
      Desktop.getDesktop().browse(page);
    } catch (IOException | RuntimeException e) {
      System.err.println("decision: cannot open " + page + ": " + e);
    }
  }

  @Override
  public void close() {
    setVisible(false);
  }

  private void fetched(int generation, ModelHub.Listing found, String error) {
    if (generation != fetchGeneration) {
      return;
    }
    listing = found;
    notice = error == null ? null : "Downloads are not available now. " + sentence(error);
    failures.clear();
    if (found != null) {
      found.problems().forEach((name, why) -> failures.put(name, "Not available now: " + why));
    }
    refresh();
  }

  private void progress(Download running, long done, long total) {
    if (download == running) {
      running.done = done;
      running.total = total;
      panel.progress(done, total);
    }
  }

  private void ended(Download running, String error) {
    if (download != running) {
      return;
    }
    download = null;
    if (error != null) {
      failures.put(running.model.name(), sentence(error));
    }
    refresh();
  }

  /** Draws the state from a fresh cache scan and the last lookup (no network). */
  private void refresh() {
    if (panel == null) {
      return;
    }
    panel.show(state(ModelCache.cacheDir()));
    if (download != null) {
      panel.progress(download.done, download.total);
    }
  }

  /** The names that huggingface.co's files give the cached models; empty until they are known. */
  private Map<String, Map<String, String>> onlineNames() {
    return listing == null ? Map.of() : ModelHub.namesByRepo(listing.rows());
  }

  private ModelsPanel.State state(Path cache) {
    List<ModelCache.Model> cached = ModelCache.scan(cache, onlineNames());
    List<ModelsPanel.Card> cards = new ArrayList<>();
    Set<String> shown = new HashSet<>();
    for (ModelHub.Curated model : ModelHub.CURATED) {
      ModelHub.Remote remote = listing == null ? null : listing.found().get(model.name());
      cards.add(
          new ModelsPanel.Card(
              model,
              ModelHub.status(cache, model, remote, cached),
              remote == null ? model.bytes() : remote.bytes(),
              remote != null));
      shown.add(model.name());
    }
    List<ModelCache.Model> others = new ArrayList<>();
    for (ModelCache.Model m : cached) {
      if (!shown.contains(m.name())) {
        others.add(m);
      }
    }
    return new ModelsPanel.State(
        cards,
        others,
        cache,
        download == null ? null : download.model.name(),
        download != null && download.cancelled,
        failures,
        notice);
  }

  /** The message without the prefix that errors in NetLogo code carry, as a sentence. */
  static String sentence(String message) {
    String prefix = "decision: ";
    String m = message == null ? "Unknown error" : message;
    m = m.startsWith(prefix) ? m.substring(prefix.length()) : m;
    return m.isEmpty() ? m : Character.toUpperCase(m.charAt(0)) + m.substring(1);
  }

  private ExecutorService fetcher() {
    if (fetcher == null) {
      fetcher = Executors.newSingleThreadExecutor(ModelsWindow::daemon);
    }
    return fetcher;
  }

  private ExecutorService downloader() {
    if (downloader == null) {
      downloader = Executors.newSingleThreadExecutor(ModelsWindow::daemon);
    }
    return downloader;
  }

  private static Thread daemon(Runnable r) {
    Thread t = new Thread(r, "decision-models");
    t.setDaemon(true);
    return t;
  }
}
