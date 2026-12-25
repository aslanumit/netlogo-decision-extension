package decision;

import java.util.AbstractMap;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.nlogo.api.Dump;
import org.nlogo.api.ExtensionException;
import org.nlogo.api.Turtle;
import org.nlogo.api.World;

/** Resolves turtle and patch variable names for the properties line of a prompt. */
public final class TurtleProperties {
  private TurtleProperties() {}

  /** Throws if any name is not a turtle (or breed) variable or a patch variable. */
  public static void validate(Turtle t, List<String> names) throws ExtensionException {
    for (String name : names) {
      resolve(t, name);
    }
  }

  /** Builds the properties line, reading current values. */
  public static String line(Turtle t, List<String> names) throws ExtensionException {
    List<Map.Entry<String, String>> pairs = new ArrayList<>();
    for (String name : names) {
      pairs.add(new AbstractMap.SimpleEntry<>(name, Dump.logoObject(resolve(t, name))));
    }
    return Prompt.propertiesLine(pairs);
  }

  /** Returns the current value of the named variable. */
  private static Object resolve(Turtle t, String name) throws ExtensionException {
    String key = name.toUpperCase(Locale.ENGLISH);
    World world = t.world();
    int turtleVars = world.program().turtlesOwn().size();
    int size = world.getVariablesArraySize(t, t.getBreed());
    for (int i = 0; i < size; i++) {
      String varName =
          i < turtleVars ? world.turtlesOwnNameAt(i) : world.breedsOwnNameAt(t.getBreed(), i);
      if (varName != null && varName.toUpperCase(Locale.ENGLISH).equals(key)) {
        return t.getVariable(i);
      }
    }
    int patchVars = world.program().patchesOwn().size();
    for (int i = 0; i < patchVars; i++) {
      if (world.program().patchesOwn().apply(i).toUpperCase(Locale.ENGLISH).equals(key)) {
        return t.getPatchHere().getVariable(i);
      }
    }
    throw new ExtensionException("decision: unknown property \"" + name + "\".");
  }
}
