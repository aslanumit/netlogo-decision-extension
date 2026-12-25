import decision.ModelsMenu
import org.nlogo.api.WorkspaceContext
import org.scalatest.funsuite.AnyFunSuite

class ModelsMenuTest extends AnyFunSuite:
  test("menu is installed only in GUI workspaces"):
    // headless app (netlogo-headless.sh, sbt test)
    assert(!ModelsMenu.shouldInstall(WorkspaceContext(false, false)))
    // BehaviorSpace run or LevelSpace headless child inside the GUI app
    assert(!ModelsMenu.shouldInstall(WorkspaceContext(true, false)))
    assert(ModelsMenu.shouldInstall(WorkspaceContext(true, true)))
