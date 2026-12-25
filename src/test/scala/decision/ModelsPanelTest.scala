package decision

import java.awt.Component
import java.awt.Container
import java.net.URI
import java.nio.file.Path
import javax.swing.JButton
import javax.swing.JLabel
import javax.swing.text.JTextComponent
import org.nlogo.theme.InterfaceColors
import org.nlogo.theme.LightTheme
import org.scalatest.funsuite.AnyFunSuite
import scala.collection.mutable.ListBuffer
import scala.jdk.CollectionConverters.*

/** The content of the Decision Models window, drawn without a screen. */
class ModelsPanelTest extends AnyFunSuite:
  InterfaceColors.setTheme(LightTheme)

  private class Clicks extends ModelsPanel.Listener:
    val all = ListBuffer[String]()
    def download(model: ModelHub.Curated): Unit = all += "download " + model.title
    def cancel(): Unit = all += "cancel"
    def delete(name: String, title: String, bytes: Long): Unit = all += s"delete $name ($title, $bytes)"
    def copy(text: String): Unit = all += "copy " + text
    def open(page: URI): Unit = all += "open " + page
    def close(): Unit = all += "close"

  private val a = ModelHub.Curated("Alpha", "Ann", "About alpha.", "o/A-GGUF", "BF16", 300000000L, java.util.List.of())
  private val b = ModelHub.Curated("Beta", "Bob", "About beta.", "o/B-GGUF", "Q8_0", 1500000000L, java.util.List.of())

  private def all(c: Component): List[Component] =
    c :: (c match
      case box: Container => box.getComponents.toList.flatMap(all)
      case _ => Nil)

  private def texts(p: ModelsPanel): List[String] = all(p).collect {
    case l: JLabel => l.getText
    case t: JTextComponent => t.getText
  }

  /** The buttons with a text (not the scroll bar's). */
  private def buttons(p: ModelsPanel): List[JButton] =
    all(p).collect { case b: JButton if !b.getText.isEmpty => b }

  private def shown(
      listener: ModelsPanel.Listener,
      cards: List[ModelsPanel.Card],
      others: List[ModelCache.Model] = Nil,
      downloading: String = null,
      cancelling: Boolean = false,
      problems: Map[String, String] = Map(),
      notice: String = null
  ): ModelsPanel =
    val p = ModelsPanel(listener)
    p.show(ModelsPanel.State(cards.asJava, others.asJava, Path.of("/cache"), downloading, cancelling, problems.asJava, notice))
    p

  private def card(m: ModelHub.Curated, s: ModelHub.Status, available: Boolean = true) =
    ModelsPanel.Card(m, s, m.bytes, available)

  test("a card names the model, its maker, its use, its size and its source"):
    val t = texts(shown(Clicks(), List(card(a, ModelHub.Status.MISSING))))
    for s <- List("Alpha", "by Ann", "About alpha.", "o/A-GGUF:BF16", "300 MB", "Web page", "Folder: /cache") do
      assert(t.contains(s), s)

  test("the button follows the state of the model"):
    val clicks = Clicks()
    def names(s: ModelHub.Status) = buttons(shown(clicks, List(card(a, s)))).map(_.getText)
    assert(names(ModelHub.Status.MISSING) == List("Download", "Close"))
    assert(names(ModelHub.Status.OUTDATED) == List("Update", "Delete", "Copy code", "Close"))
    assert(names(ModelHub.Status.DOWNLOADED) == List("Delete", "Copy code", "Close"))
    buttons(shown(clicks, List(card(a, ModelHub.Status.OUTDATED)))).foreach(_.doClick(0))
    assert(clicks.all.toList == List("download Alpha", "delete o/A-GGUF:BF16 (Alpha, 300000000)", "copy decision:select-model \"o/A-GGUF:BF16\"", "close"))

  test("a model whose file is not known cannot be downloaded"):
    val p = shown(
      Clicks(),
      List(card(a, ModelHub.Status.MISSING, available = false)),
      problems = Map("o/A-GGUF:BF16" -> "Not here"),
      notice = "Offline"
    )
    assert(!buttons(p).head.isEnabled)
    assert(texts(p).contains("Not here") && texts(p).contains("Offline"))

  test("a download shows its progress in the card and holds back the others"):
    val clicks = Clicks()
    val cards = List(card(a, ModelHub.Status.MISSING), card(b, ModelHub.Status.MISSING))
    val p = shown(clicks, cards, downloading = "o/B-GGUF:Q8_0")
    p.progress(600000000L, 1500000000L)
    assert(texts(p).contains("600 MB of 1.5 GB"))
    assert(buttons(p).map(x => (x.getText, x.isEnabled)) == List(("Download", false), ("Cancel", true), ("Close", true)))
    buttons(p)(1).doClick(0)
    assert(clicks.all.toList == List("cancel"))
    val stopping = shown(clicks, cards, downloading = "o/B-GGUF:Q8_0", cancelling = true)
    assert(buttons(stopping).map(x => (x.getText, x.isEnabled)).contains(("Cancelling...", false)))
    shown(clicks, cards).progress(1, 2) // no download: nothing to update

  test("other models on the computer are listed with the code that loads them"):
    val clicks = Clicks()
    val other = ModelCache.Model("x/Y-GGUF/Y.gguf", 5000000L, "/cache/Y.gguf")
    val p = shown(clicks, Nil, others = List(other))
    assert(texts(p).contains("Also on this computer") && texts(p).contains("x/Y-GGUF/Y.gguf"))
    buttons(p).init.foreach(_.doClick(0))
    val delete = "delete x/Y-GGUF/Y.gguf (x/Y-GGUF/Y.gguf, 5000000)"
    assert(clicks.all.toList == List(delete, "copy decision:select-model \"/cache/Y.gguf\""))
    assert(!texts(shown(clicks, Nil)).contains("Also on this computer"))

  test("nothing can be deleted during a download"):
    val p = shown(Clicks(), List(card(a, ModelHub.Status.DOWNLOADED), card(b, ModelHub.Status.MISSING)), downloading = b.name)
    assert(buttons(p).filter(_.getText == "Delete").map(_.isEnabled) == List(false))

  test("the recommended models are named the way decision:select-model takes them"):
    val names = ModelHub.CURATED.asScala.map(_.name).toList
    assert(names.distinct == names)
    for m <- ModelHub.CURATED.asScala do
      assert(ModelCache.isValidRepoId(m.repo) && ModelCache.isQuantTag(m.tag), m.name)
      assert(m.about.endsWith(".") && m.about.length <= 80, m.name)
    assert(names.filter(_.startsWith("umitaslan/")) == List("umitaslan/NetLogo-MicroSims-Sheep-0.8B-GGUF:BF16"))

  test("error messages lose the prefix of NetLogo errors"):
    assert(ModelsWindow.sentence("decision: cannot reach x") == "Cannot reach x")
    assert(ModelsWindow.sentence(null) == "Unknown error")
