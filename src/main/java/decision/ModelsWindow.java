package decision;

import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Component;
import java.awt.Cursor;
import java.awt.Desktop;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Frame;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.Insets;
import java.awt.Toolkit;
import java.awt.datatransfer.StringSelection;
import java.awt.event.ActionEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.io.IOException;
import java.net.URI;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import javax.swing.AbstractAction;
import javax.swing.BorderFactory;
import javax.swing.BoxLayout;
import javax.swing.JComponent;
import javax.swing.JDialog;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JSeparator;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import javax.swing.Timer;
import org.nlogo.swing.Button;
import org.nlogo.theme.InterfaceColors;

/**
 * The Decision Models window: the GGUF models in the Hugging Face cache, each with a Copy button
 * for its {@code decision:select-model} name, and below them the GGUF models of the account {@link
 * ModelHub#author()} on huggingface.co, each with a Download button. Swing state is touched on the
 * Swing thread only; listing and downloading run on two background threads.
 */
final class ModelsWindow extends JDialog {
  static final String TITLE = "Decision Models";
  private static final int COPIED_MILLIS = 1500;
  private static final int MAX_LIST_HEIGHT = 400;
  private static final long PROGRESS_MILLIS = 200;

  private ExecutorService fetcher;
  private ExecutorService downloader;
  private int fetchGeneration;
  private Future<?> fetchTask;
  private String author = ModelHub.author();
  private List<ModelHub.Remote> remotes;
  private String remoteError;
  private DownloadDialog download;

  ModelsWindow(Frame owner) {
    super(owner, TITLE, false);
    setDefaultCloseOperation(HIDE_ON_CLOSE);
  }

  /** Rescans the cache, fetches the account's models in the background and shows the window. */
  void showModels() {
    author = ModelHub.author();
    remotes = null;
    remoteError = null;
    int generation = ++fetchGeneration;
    String who = author;
    if (fetchTask != null) {
      fetchTask.cancel(true);
    }
    fetchTask =
        fetcher()
            .submit(() -> {
              List<ModelHub.Remote> list = null;
              String error = null;
              try {
                list = ModelHub.list(ModelHub.DEFAULT_BASE, who);
              } catch (IOException | RuntimeException e) {
                error = e.getMessage();
              }
              List<ModelHub.Remote> fetched = list;
              String failure = error;
              SwingUtilities.invokeLater(() -> fetched(generation, fetched, failure));
            });
    rebuild();
    setVisible(true);
    toFront();
  }

  /** Rebuilds both sections from a fresh cache scan and the last fetched list (no network). */
  void refresh() {
    if (isDisplayable()) {
      rebuild();
    }
  }

  /** Cancels a running download, closes its progress window and this window, stops the threads. */
  void close() {
    if (download != null) {
      download.cancel();
      download.dispose();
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

  private void fetched(int generation, List<ModelHub.Remote> list, String error) {
    if (generation != fetchGeneration) {
      return;
    }
    remotes = list;
    remoteError = error;
    refresh();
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

  private void startDownload(ModelHub.Remote model) {
    if (download != null) {
      return;
    }
    DownloadDialog dialog = new DownloadDialog((Frame) getOwner(), model.name());
    download = dialog;
    dialog.progress(0, model.bytes());
    dialog.setVisible(true);
    Path cache = ModelCache.cacheDir();
    Future<?> task =
        downloader()
            .submit(() -> {
              long[] last = {0};
              boolean done = false;
              String error = null;
              try {
                done =
                    ModelHub.download(
                        ModelHub.DEFAULT_BASE,
                        cache,
                        model,
                        (d, t) -> {
                          long now = System.currentTimeMillis();
                          if (now - last[0] >= PROGRESS_MILLIS || d == t) {
                            last[0] = now;
                            SwingUtilities.invokeLater(() -> dialog.progress(d, t));
                          }
                        },
                        dialog::isCancelled);
              } catch (IOException | RuntimeException e) {
                error = e.getMessage();
              }
              boolean finished = done;
              String failure = error;
              SwingUtilities.invokeLater(() -> downloadEnded(dialog, finished, failure));
            });
    dialog.onCancel(() -> task.cancel(true));
    refresh();
  }

  private void downloadEnded(DownloadDialog dialog, boolean finished, String error) {
    if (download != dialog) {
      return;
    }
    download = null;
    if (error != null) {
      dialog.failed(error);
    } else {
      dialog.dispose();
    }
    refresh();
  }

  private void rebuild() {
    Path dir = ModelCache.cacheDir();
    List<ModelCache.Model> models =
        ModelCache.scan(dir, remotes == null ? Map.of() : ModelHub.namesByRepo(remotes));
    Color background = InterfaceColors.dialogBackground();
    Color text = InterfaceColors.dialogText();

    JPanel local = new JPanel(new BorderLayout(0, 10));
    local.setBackground(background);
    if (models.isEmpty()) {
      local.add(
          label(
              "<html>No downloaded models found in "
                  + escape(dir.toString())
                  + ".<br>decision:select-model \"user/repo:quant\" downloads one.</html>",
              text),
          BorderLayout.CENTER);
    } else {
      local.add(
          label(
              "<html>Models in "
                  + escape(dir.toString())
                  + ".<br>Copy a name and use it with decision:select-model.</html>",
              text),
          BorderLayout.NORTH);
      local.add(listSection(models, background, text), BorderLayout.CENTER);
    }

    JPanel sections = new JPanel();
    sections.setLayout(new BoxLayout(sections, BoxLayout.Y_AXIS));
    sections.setBackground(background);
    local.setAlignmentX(Component.LEFT_ALIGNMENT);
    sections.add(local);
    JComponent hub = hubSection(dir, background, text);
    hub.setAlignmentX(Component.LEFT_ALIGNMENT);
    sections.add(hub);

    JPanel content = new JPanel(new BorderLayout(0, 10));
    content.setBackground(background);
    content.setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));
    content.add(sections, BorderLayout.CENTER);
    JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT, 0, 0));
    buttons.setBackground(background);
    buttons.add(new Button(new CloseAction(this)));
    content.add(buttons, BorderLayout.SOUTH);

    boolean visible = isVisible();
    setContentPane(content);
    pack();
    if (!visible) {
      setLocationRelativeTo(getOwner());
    }
  }

  /** The account's models: loading text, the fetch error, the empty text, or the rows. */
  private JComponent hubSection(Path cache, Color background, Color text) {
    JPanel hub = new JPanel(new BorderLayout(0, 8));
    hub.setBackground(background);
    hub.setBorder(BorderFactory.createEmptyBorder(12, 0, 0, 0));
    JPanel top = new JPanel(new BorderLayout(0, 8));
    top.setBackground(background);
    top.add(new JSeparator(), BorderLayout.NORTH);
    top.add(
        label("<html><b>Available from huggingface.co/" + escape(author) + "</b></html>", text));
    hub.add(top, BorderLayout.NORTH);
    if (remoteError != null) {
      hub.add(label("<html>" + escape(remoteError) + "</html>", text), BorderLayout.CENTER);
    } else if (remotes == null) {
      hub.add(label("Loading models from huggingface.co/" + author + "...", text));
    } else if (remotes.isEmpty()) {
      hub.add(label("No GGUF models are published on huggingface.co/" + author + " yet.", text));
    } else {
      JPanel rows = new JPanel(new GridBagLayout());
      rows.setBackground(background);
      GridBagConstraints c = new GridBagConstraints();
      c.gridy = 0;
      for (ModelHub.Remote r : remotes) {
        c.insets = new Insets(2, 0, 2, 12);
        c.gridx = 0;
        c.weightx = 1;
        c.anchor = GridBagConstraints.WEST;
        c.fill = GridBagConstraints.HORIZONTAL;
        rows.add(nameField(r.name(), background, text), c);
        c.gridx = 1;
        c.weightx = 0;
        c.fill = GridBagConstraints.NONE;
        rows.add(pageLink(ModelHub.pageUrl(ModelHub.DEFAULT_BASE, r.repo()), background, text), c);
        c.gridx = 2;
        c.anchor = GridBagConstraints.EAST;
        rows.add(label(ModelCache.formatSize(r.bytes()), text), c);
        c.gridx = 3;
        c.insets = new Insets(2, 0, 2, 0);
        if (ModelHub.isDownloaded(cache, r)) {
          rows.add(label("Downloaded", text), c);
        } else {
          Button button = new Button(new DownloadAction(this, r));
          button.setEnabled(download == null);
          rows.add(button, c);
        }
        c.gridy++;
      }
      hub.add(scroll(rows, background), BorderLayout.CENTER);
    }
    return hub;
  }

  /** "page", opening the repo page in the browser; the URL as text if there is no browser. */
  private static Component pageLink(URI url, Color background, Color text) {
    Desktop desktop = Desktop.isDesktopSupported() ? Desktop.getDesktop() : null;
    if (desktop == null || !desktop.isSupported(Desktop.Action.BROWSE)) {
      return nameField(url.toString(), background, text);
    }
    JLabel link = label("<html><u>page</u></html>", text);
    link.setToolTipText(url.toString());
    link.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
    link.addMouseListener(
        new MouseAdapter() {
          @Override
          public void mouseClicked(MouseEvent e) {
            try {
              desktop.browse(url);
            } catch (IOException | RuntimeException ex) {
              System.err.println("decision: cannot open " + url + ": " + ex);
            }
          }
        });
    return link;
  }

  /** The downloaded models, kept as its own section next to the account's models. */
  private static JComponent listSection(
      List<ModelCache.Model> models, Color background, Color text) {
    JPanel rows = new JPanel(new GridBagLayout());
    rows.setBackground(background);
    GridBagConstraints c = new GridBagConstraints();
    c.insets = new Insets(2, 0, 2, 12);
    c.gridy = 0;
    for (ModelCache.Model m : models) {
      c.gridx = 0;
      c.weightx = 1;
      c.anchor = GridBagConstraints.WEST;
      c.fill = GridBagConstraints.HORIZONTAL;
      rows.add(nameField(m.name(), background, text), c);
      c.gridx = 1;
      c.weightx = 0;
      c.anchor = GridBagConstraints.EAST;
      c.fill = GridBagConstraints.NONE;
      rows.add(label(ModelCache.formatSize(m.bytes()), text), c);
      c.gridx = 2;
      c.insets = new Insets(2, 0, 2, 0);
      rows.add(new Button(new CopyAction(m.copyText())), c);
      c.insets = new Insets(2, 0, 2, 12);
      c.gridy++;
    }
    return scroll(rows, background);
  }

  private static JComponent scroll(JPanel rows, Color background) {
    JScrollPane scroll = new JScrollPane(rows);
    scroll.setBorder(BorderFactory.createEmptyBorder());
    scroll.getViewport().setBackground(background);
    Dimension size = rows.getPreferredSize();
    scroll.setPreferredSize(
        new Dimension(size.width + 4, Math.min(size.height + 4, MAX_LIST_HEIGHT)));
    return scroll;
  }

  /** A read-only, selectable field, so the name can also be copied by hand. */
  private static Component nameField(String name, Color background, Color text) {
    JTextField field = new JTextField(name);
    field.setEditable(false);
    field.setBorder(BorderFactory.createEmptyBorder());
    field.setBackground(background);
    field.setForeground(text);
    field.setFont(new Font(Font.MONOSPACED, Font.PLAIN, field.getFont().getSize()));
    field.setColumns(Math.max(name.length(), 20));
    return field;
  }

  private static JLabel label(String s, Color text) {
    JLabel label = new JLabel(s);
    label.setForeground(text);
    return label;
  }

  private static String escape(String s) {
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
  }

  /** Puts the copy text on the clipboard and reads "Copied" for a moment. */
  private static final class CopyAction extends AbstractAction {
    private final String text;
    private final Timer reset;

    CopyAction(String text) {
      super("Copy");
      this.text = text;
      this.reset = new Timer(COPIED_MILLIS, null);
      reset.setRepeats(false);
      reset.addActionListener(e -> putValue(NAME, "Copy"));
    }

    @Override
    public void actionPerformed(ActionEvent e) {
      Toolkit.getDefaultToolkit().getSystemClipboard().setContents(new StringSelection(text), null);
      putValue(NAME, "Copied");
      reset.restart();
    }
  }

  /** Starts the download of one model (one at a time). */
  private static final class DownloadAction extends AbstractAction {
    private final ModelsWindow window;
    private final ModelHub.Remote model;

    DownloadAction(ModelsWindow window, ModelHub.Remote model) {
      super("Download");
      this.window = window;
      this.model = model;
    }

    @Override
    public void actionPerformed(ActionEvent e) {
      window.startDownload(model);
    }
  }

  private static final class CloseAction extends AbstractAction {
    private final JDialog dialog;

    CloseAction(JDialog dialog) {
      super("Close");
      this.dialog = dialog;
    }

    @Override
    public void actionPerformed(ActionEvent e) {
      dialog.setVisible(false);
    }
  }
}
