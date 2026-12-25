package decision;

import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.FlowLayout;
import java.awt.Frame;
import java.awt.event.ActionEvent;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.util.Locale;
import javax.swing.AbstractAction;
import javax.swing.BorderFactory;
import javax.swing.JDialog;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JProgressBar;
import org.nlogo.swing.Button;
import org.nlogo.theme.InterfaceColors;

/**
 * The progress window of one model download: name, bar, "X of Y (P%)" and Cancel. Owned by the
 * NetLogo frame and not modal, so hiding the Decision Models window does not hide it. All methods
 * run on the Swing thread; the download thread only reads {@link #isCancelled()}.
 */
final class DownloadDialog extends JDialog {
  private static final int STEPS = 1000;
  private static final int TEXT_WIDTH = 420;

  private final JProgressBar bar = new JProgressBar(0, STEPS);
  private final JLabel status = new JLabel(" ");
  private final ButtonAction button = new ButtonAction();
  private volatile boolean cancelled;
  private Runnable onCancel = () -> {};

  DownloadDialog(Frame owner, String name) {
    super(owner, "Downloading", false);
    setDefaultCloseOperation(DO_NOTHING_ON_CLOSE);
    addWindowListener(
        new WindowAdapter() {
          @Override
          public void windowClosing(WindowEvent e) {
            button.actionPerformed(null);
          }
        });
    Color background = InterfaceColors.dialogBackground();
    Color text = InterfaceColors.dialogText();
    JPanel content = new JPanel(new BorderLayout(0, 8));
    content.setBackground(background);
    content.setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));
    JLabel title = new JLabel(name);
    title.setForeground(text);
    status.setForeground(text);
    JPanel middle = new JPanel(new BorderLayout(0, 6));
    middle.setBackground(background);
    middle.add(bar, BorderLayout.NORTH);
    middle.add(status, BorderLayout.CENTER);
    JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT, 0, 0));
    buttons.setBackground(background);
    buttons.add(new Button(button));
    content.add(title, BorderLayout.NORTH);
    content.add(middle, BorderLayout.CENTER);
    content.add(buttons, BorderLayout.SOUTH);
    setContentPane(content);
    pack();
    setSize(Math.max(getWidth(), TEXT_WIDTH), getHeight());
    setLocationRelativeTo(owner);
  }

  /** True once the user pressed Cancel or closed the window. */
  boolean isCancelled() {
    return cancelled;
  }

  /** Also run on Cancel, to interrupt a download blocked on a stalled connection. */
  void onCancel(Runnable action) {
    onCancel = action;
  }

  /** Sets the flag the download polls (used when the extension unloads). */
  void cancel() {
    cancelled = true;
  }

  void progress(long done, long total) {
    int value = total > 0 ? (int) Math.min(STEPS, done * STEPS / total) : 0;
    bar.setValue(value);
    status.setText(
        String.format(
            Locale.ROOT,
            "%s of %s (%d%%)",
            ModelCache.formatSize(done),
            ModelCache.formatSize(total),
            value / 10));
  }

  /** Shows the error and turns Cancel into Close. */
  void failed(String message) {
    status.setText(
        "<html><body style='width:" + TEXT_WIDTH + "px'>" + escape(message) + "</body></html>");
    button.close = true;
    button.setEnabled(true);
    button.putValue(javax.swing.Action.NAME, "Close");
    pack();
  }

  private static String escape(String s) {
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
  }

  /** Cancel while the download runs; Close after a failure. */
  private final class ButtonAction extends AbstractAction {
    private boolean close;

    ButtonAction() {
      super("Cancel");
    }

    @Override
    public void actionPerformed(ActionEvent e) {
      if (close) {
        dispose();
      } else {
        cancelled = true;
        status.setText("Cancelling...");
        setEnabled(false);
        onCancel.run();
      }
    }
  }
}
