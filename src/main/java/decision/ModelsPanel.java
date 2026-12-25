package decision;

import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Component;
import java.awt.Cursor;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.Point;
import java.awt.Rectangle;
import java.awt.RenderingHints;
import java.awt.event.ActionEvent;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.net.URI;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import javax.swing.AbstractAction;
import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JProgressBar;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JTextField;
import javax.swing.ScrollPaneConstants;
import javax.swing.Scrollable;
import javax.swing.Timer;
import org.nlogo.swing.DialogButton;
import org.nlogo.swing.ScrollPane;
import org.nlogo.theme.InterfaceColors;

/**
 * The content of the Decision Models window: a card per recommended model, then the other models on
 * this computer. It only draws a {@link State} and passes clicks to its {@link Listener}, so tests
 * can use it without a screen.
 */
final class ModelsPanel extends JPanel {
  static final int WIDTH = 720;
  private static final int MAX_LIST_HEIGHT = 600;
  private static final int TEXT_WIDTH = 420;
  private static final int SCROLL_GAP = 10;
  private static final int COPIED_MILLIS = 1500;
  private static final int STEPS = 1000;

  /**
   * One recommended model as it stands. {@code available}: its file on huggingface.co is known, so
   * that it can be downloaded.
   */
  record Card(ModelHub.Curated model, ModelHub.Status status, long bytes, boolean available) {}

  /**
   * What the window shows. {@code downloading} is the name of the model being downloaded, or null;
   * {@code problems} says what went wrong with a model, by name; {@code notice} is a line for the
   * whole list, or null.
   */
  record State(
      List<Card> cards,
      List<ModelCache.Model> others,
      Path cacheDir,
      String downloading,
      boolean cancelling,
      Map<String, String> problems,
      String notice) {}

  /** What the buttons and links do. Models are given by name. */
  interface Listener {
    void download(ModelHub.Curated model);

    void cancel();

    /** Asks for confirmation and deletes a model; {@code title} names it for people. */
    void delete(String name, String title, long bytes);

    void copy(String text);

    void open(URI page);

    void close();
  }

  private final Listener listener;
  private final Color background = InterfaceColors.dialogBackground();
  private final Color text = InterfaceColors.dialogText();
  private final Color muted = blend(text, background, 0.62);
  private JProgressBar bar;
  private JLabel progressText;
  private JScrollPane scroll;

  ModelsPanel(Listener listener) {
    super(new BorderLayout(0, 12));
    this.listener = listener;
    setBackground(background);
    setBorder(BorderFactory.createEmptyBorder(16, 16, 14, 16));
  }

  /** Draws {@code state}, keeping the scroll position. */
  void show(State state) {
    Point position = scroll == null ? null : scroll.getViewport().getViewPosition();
    removeAll();
    bar = null;
    progressText = null;
    add(header(state), BorderLayout.NORTH);
    scroll = list(state);
    add(scroll, BorderLayout.CENTER);
    add(footer(state), BorderLayout.SOUTH);
    revalidate();
    repaint();
    if (position != null) {
      validate();
      scroll.getViewport().setViewPosition(position);
    }
  }

  /** Updates the bar of the running download, if one is shown. */
  void progress(long done, long total) {
    if (bar == null) {
      return;
    }
    int value = total > 0 ? (int) Math.min(STEPS, done * STEPS / total) : 0;
    bar.setValue(value);
    progressText.setText(
        String.format(
            Locale.ROOT, "%s of %s", ModelCache.formatSize(done), ModelCache.formatSize(total)));
  }

  /** The line of NetLogo code that loads a model. */
  static String code(String name) {
    return "decision:select-model \"" + name + "\"";
  }

  private JComponent header(State state) {
    JPanel header = column();
    header.add(left(label("Decision models", text, Font.BOLD, 4)));
    header.add(Box.createVerticalStrut(4));
    header.add(
        left(
            label(
                "Download a model, then paste its code into your setup procedure.",
                muted,
                Font.PLAIN,
                0)));
    if (state.notice() != null) {
      header.add(Box.createVerticalStrut(6));
      header.add(left(wrapped(state.notice(), text, WIDTH - 40)));
    }
    return header;
  }

  private JScrollPane list(State state) {
    JPanel list = column();
    for (Card card : state.cards()) {
      list.add(left(card(card, state)));
      list.add(Box.createVerticalStrut(8));
    }
    if (!state.others().isEmpty()) {
      list.add(Box.createVerticalStrut(8));
      list.add(left(label("Also on this computer", text, Font.BOLD, 0)));
      list.add(Box.createVerticalStrut(6));
      for (ModelCache.Model m : state.others()) {
        list.add(left(row(m, state)));
      }
    }
    JPanel top = new Page();
    top.setBackground(background);
    top.setBorder(BorderFactory.createEmptyBorder(0, 0, 0, SCROLL_GAP));
    top.add(list, BorderLayout.NORTH);
    JScrollPane pane =
        new ScrollPane(
            top,
            ScrollPaneConstants.VERTICAL_SCROLLBAR_AS_NEEDED,
            ScrollPaneConstants.HORIZONTAL_SCROLLBAR_NEVER);
    pane.setBorder(BorderFactory.createEmptyBorder());
    pane.setBackground(background);
    pane.getViewport().setBackground(background);
    int height = Math.min(top.getPreferredSize().height, MAX_LIST_HEIGHT);
    pane.setPreferredSize(new Dimension(WIDTH, height));
    return pane;
  }

  private JComponent card(Card card, State state) {
    ModelHub.Curated model = card.model();
    boolean active = model.name().equals(state.downloading());
    JPanel words = column();
    words.setOpaque(false);
    JPanel title = line();
    title.add(label(model.title(), text, Font.BOLD, 1));
    title.add(Box.createHorizontalStrut(8));
    title.add(label("by " + model.maker(), muted, Font.PLAIN, -1));
    words.add(left(title));
    words.add(Box.createVerticalStrut(3));
    words.add(left(wrapped(model.about(), text, TEXT_WIDTH)));
    words.add(Box.createVerticalStrut(4));
    JPanel source = line();
    source.add(selectable(model.name(), muted));
    source.add(Box.createHorizontalStrut(10));
    source.add(link("Web page", ModelHub.pageUrl(ModelHub.DEFAULT_BASE, model.repo())));
    words.add(left(source));
    String remark = state.problems().get(model.name());
    if (remark != null) {
      words.add(Box.createVerticalStrut(6));
      words.add(left(wrapped(remark, text, TEXT_WIDTH)));
    }

    JPanel side = new JPanel(new BorderLayout(0, 6));
    side.setOpaque(false);
    side.add(active ? progressLine(card.bytes()) : sizeLine(card), BorderLayout.NORTH);
    JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT, 6, 0));
    buttons.setOpaque(false);
    if (active) {
      DialogButton cancel =
          button(false, state.cancelling() ? "Cancelling..." : "Cancel", listener::cancel);
      cancel.setEnabled(!state.cancelling());
      buttons.add(cancel);
    } else {
      boolean here = card.status() != ModelHub.Status.MISSING;
      if (card.status() != ModelHub.Status.DOWNLOADED) {
        DialogButton get =
            button(!here, here ? "Update" : "Download", () -> listener.download(model));
        get.setEnabled(card.available() && state.downloading() == null);
        buttons.add(get);
      }
      if (here) {
        buttons.add(deleteButton(model.name(), model.title(), card.bytes(), state));
        buttons.add(copyButton(code(model.name())));
      }
    }
    side.add(buttons, BorderLayout.SOUTH);

    JPanel box = new Rounded(blend(text, background, 0.04), blend(text, background, 0.18));
    box.setLayout(new BorderLayout(12, 0));
    box.setBorder(BorderFactory.createEmptyBorder(10, 14, 10, 8));
    JPanel top = new JPanel(new BorderLayout());
    top.setOpaque(false);
    top.add(words, BorderLayout.NORTH);
    box.add(top, BorderLayout.CENTER);
    box.add(side, BorderLayout.EAST);
    box.setMaximumSize(new Dimension(Integer.MAX_VALUE, box.getPreferredSize().height));
    return box;
  }

  private JComponent sizeLine(Card card) {
    String size = ModelCache.formatSize(card.bytes());
    String words =
        switch (card.status()) {
          case DOWNLOADED -> size + ", downloaded";
          case OUTDATED -> size + ", new version";
          case MISSING -> size;
        };
    JLabel label = label(words, muted, Font.PLAIN, -1);
    label.setHorizontalAlignment(JLabel.RIGHT);
    label.setBorder(BorderFactory.createEmptyBorder(2, 0, 0, 6));
    return label;
  }

  private JComponent progressLine(long bytes) {
    bar = new JProgressBar(0, STEPS);
    bar.setPreferredSize(new Dimension(150, bar.getPreferredSize().height));
    progressText = label(" ", muted, Font.PLAIN, -1);
    progressText.setHorizontalAlignment(JLabel.RIGHT);
    JPanel panel = new JPanel(new BorderLayout(0, 2));
    panel.setOpaque(false);
    panel.setBorder(BorderFactory.createEmptyBorder(2, 0, 0, 6));
    panel.add(progressText, BorderLayout.NORTH);
    panel.add(bar, BorderLayout.SOUTH);
    progress(0, bytes);
    return panel;
  }

  /** A model that is not one of the recommended ones. */
  private JComponent row(ModelCache.Model m, State state) {
    String remark = state.problems().get(m.name());
    JPanel words = column();
    words.setOpaque(false);
    words.add(Box.createVerticalStrut(4));
    words.add(left(selectable(m.name(), text)));
    if (remark != null) {
      words.add(Box.createVerticalStrut(4));
      words.add(left(wrapped(remark, text, TEXT_WIDTH)));
    }
    JPanel side = new JPanel(new FlowLayout(FlowLayout.RIGHT, 6, 0));
    side.setOpaque(false);
    side.add(label(ModelCache.formatSize(m.bytes()), muted, Font.PLAIN, -1));
    side.add(deleteButton(m.name(), m.name(), m.bytes(), state));
    side.add(copyButton(code(m.copyText())));
    JPanel row = new JPanel(new BorderLayout(12, 0));
    row.setOpaque(false);
    row.setBorder(BorderFactory.createEmptyBorder(2, 14, 2, 8));
    row.add(words, BorderLayout.CENTER);
    row.add(side, BorderLayout.EAST);
    return row;
  }

  private DialogButton deleteButton(String name, String title, long bytes, State state) {
    DialogButton delete = button(false, "Delete", () -> listener.delete(name, title, bytes));
    delete.setEnabled(state.downloading() == null);
    return delete;
  }

  private JComponent footer(State state) {
    JPanel footer = new JPanel(new BorderLayout(12, 0));
    footer.setBackground(background);
    JLabel folder = label("Folder: " + state.cacheDir(), muted, Font.PLAIN, -2);
    folder.setToolTipText(state.cacheDir().toString());
    footer.add(folder, BorderLayout.CENTER);
    footer.add(button(false, "Close", listener::close), BorderLayout.EAST);
    return footer;
  }

  private JPanel column() {
    JPanel panel = new JPanel();
    panel.setLayout(new BoxLayout(panel, BoxLayout.Y_AXIS));
    panel.setBackground(background);
    return panel;
  }

  private static JPanel line() {
    JPanel panel = new JPanel();
    panel.setLayout(new BoxLayout(panel, BoxLayout.X_AXIS));
    panel.setOpaque(false);
    return panel;
  }

  private static JComponent left(JComponent c) {
    c.setAlignmentX(Component.LEFT_ALIGNMENT);
    return c;
  }

  private static JLabel label(String words, Color color, int style, int larger) {
    JLabel label = new JLabel(words);
    label.putClientProperty("html.disable", Boolean.TRUE);
    label.setForeground(color);
    Font font = label.getFont();
    label.setFont(font.deriveFont(style, font.getSize2D() + larger));
    return label;
  }

  /** Text that breaks into lines of at most {@code width} pixels. */
  private static JTextArea wrapped(String words, Color color, int width) {
    JTextArea area = new JTextArea(words);
    area.setFont(new JLabel().getFont());
    area.setForeground(color);
    area.setOpaque(false);
    area.setEditable(false);
    area.setFocusable(false);
    area.setLineWrap(true);
    area.setWrapStyleWord(true);
    area.setBorder(BorderFactory.createEmptyBorder());
    area.setSize(width, Short.MAX_VALUE);
    Dimension size = new Dimension(width, area.getPreferredSize().height);
    area.setPreferredSize(size);
    area.setMaximumSize(size);
    return area;
  }

  /** A model's name, which can be selected and copied by hand (for a chooser, for example). */
  private static JTextField selectable(String name, Color color) {
    JTextField field = new JTextField(name);
    field.setEditable(false);
    field.setBorder(BorderFactory.createEmptyBorder());
    field.setOpaque(false);
    field.setForeground(color);
    field.setFont(new Font(Font.MONOSPACED, Font.PLAIN, field.getFont().getSize() - 1));
    field.setToolTipText(name);
    field.setCaretPosition(0);
    field.setMaximumSize(field.getPreferredSize());
    return field;
  }

  private JLabel link(String words, URI page) {
    JLabel link = label(words, blend(InterfaceColors.infoLink(), text, 0.6), Font.PLAIN, -1);
    link.setToolTipText(page.toString());
    link.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
    link.addMouseListener(
        new MouseAdapter() {
          @Override
          public void mouseClicked(MouseEvent e) {
            listener.open(page);
          }
        });
    return link;
  }

  private static DialogButton button(boolean primary, String name, Runnable run) {
    return new DialogButton(primary, new Click(name, run));
  }

  private DialogButton copyButton(String code) {
    DialogButton copy = new DialogButton(false, new CopyAction(listener, code));
    copy.setToolTipText(code);
    copy.setPreferredSize(copy.getPreferredSize()); // the same width for "Copied"
    return copy;
  }

  /** {@code share} of {@code a} over {@code b}. */
  private static Color blend(Color a, Color b, double share) {
    return new Color(
        (int) Math.round(a.getRed() * share + b.getRed() * (1 - share)),
        (int) Math.round(a.getGreen() * share + b.getGreen() * (1 - share)),
        (int) Math.round(a.getBlue() * share + b.getBlue() * (1 - share)));
  }

  /** The scrolled content: as wide as the window, never wider. */
  private static final class Page extends JPanel implements Scrollable {
    Page() {
      super(new BorderLayout());
    }

    @Override
    public Dimension getPreferredScrollableViewportSize() {
      return getPreferredSize();
    }

    @Override
    public int getScrollableUnitIncrement(Rectangle visible, int orientation, int direction) {
      return 16;
    }

    @Override
    public int getScrollableBlockIncrement(Rectangle visible, int orientation, int direction) {
      return visible.height - 32;
    }

    @Override
    public boolean getScrollableTracksViewportWidth() {
      return true;
    }

    @Override
    public boolean getScrollableTracksViewportHeight() {
      return false;
    }
  }

  /** A panel with a thin border and round corners. */
  private static final class Rounded extends JPanel {
    private static final int ARC = 12;
    private final Color fill;
    private final Color line;

    Rounded(Color fill, Color line) {
      this.fill = fill;
      this.line = line;
      setOpaque(false);
    }

    @Override
    protected void paintComponent(Graphics g) {
      Graphics2D g2 = (Graphics2D) g.create();
      g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
      g2.setColor(fill);
      g2.fillRoundRect(0, 0, getWidth() - 1, getHeight() - 1, ARC, ARC);
      g2.setColor(line);
      g2.drawRoundRect(0, 0, getWidth() - 1, getHeight() - 1, ARC, ARC);
      g2.dispose();
    }
  }

  private static final class Click extends AbstractAction {
    private final Runnable run;

    Click(String name, Runnable run) {
      super(name);
      this.run = run;
    }

    @Override
    public void actionPerformed(ActionEvent e) {
      run.run();
    }
  }

  /** Copies a line of code and reads "Copied" for a moment. */
  private static final class CopyAction extends AbstractAction {
    private static final String COPY = "Copy code";
    private final Listener listener;
    private final String code;
    private final Timer reset = new Timer(COPIED_MILLIS, null);

    CopyAction(Listener listener, String code) {
      super(COPY);
      this.listener = listener;
      this.code = code;
      reset.setRepeats(false);
      reset.addActionListener(e -> putValue(NAME, COPY));
    }

    @Override
    public void actionPerformed(ActionEvent e) {
      listener.copy(code);
      putValue(NAME, "Copied");
      reset.restart();
    }
  }
}
