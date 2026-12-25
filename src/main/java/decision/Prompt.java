package decision;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Prompt assembly for decision primitives. */
public final class Prompt {
  private Prompt() {}

  /** Joins the non-empty parts with newlines and appends the {@code Answer:} line. */
  public static String assemble(String context, String propertiesLine, String state) {
    List<String> parts = new ArrayList<>();
    for (String part : new String[] {context, propertiesLine, state}) {
      if (part != null && !part.isEmpty()) {
        parts.add(part);
      }
    }
    parts.add("Answer:");
    return String.join("\n", parts);
  }

  /**
   * The start of {@link #assemble}'s prompt that all turtles share: the context and the newline
   * after it, or an empty string without a context.
   */
  public static String shared(String context) {
    return context == null || context.isEmpty() ? "" : context + "\n";
  }

  /** What {@code decision:prompt} shows in place of a turtle's snapshot. */
  public static String snapshotLine(int width, int height) {
    return "[snapshot " + width + "x" + height + "]";
  }

  /** The question a native decision model gets when no context is set. */
  public static final String DEFAULT_QUESTION = "Pick the best option.";

  /** A native decision model's question: the context, or {@link #DEFAULT_QUESTION}. */
  public static String instructions(String context) {
    return context == null || context.isEmpty() ? DEFAULT_QUESTION : context;
  }

  /** A native decision model's state: the non-empty parts joined with newlines. */
  public static String decisionState(String propertiesLine, String state) {
    List<String> parts = new ArrayList<>();
    for (String part : new String[] {propertiesLine, state}) {
      if (part != null && !part.isEmpty()) {
        parts.add(part);
      }
    }
    return String.join("\n", parts);
  }

  /** What {@code decision:prompt} shows for a native decision model: question, then state. */
  public static String decisionPrompt(String instructions, String decisionState) {
    return decisionState.isEmpty() ? instructions : instructions + "\n" + decisionState;
  }

  /** Formats name/value pairs as {@code "a 1, b 2."}; an empty list gives an empty string. */
  public static String propertiesLine(List<Map.Entry<String, String>> nameValues) {
    if (nameValues.isEmpty()) {
      return "";
    }
    StringBuilder sb = new StringBuilder();
    for (Map.Entry<String, String> e : nameValues) {
      if (sb.length() > 0) {
        sb.append(", ");
      }
      sb.append(e.getKey()).append(' ').append(e.getValue());
    }
    return sb.append('.').toString();
  }
}
