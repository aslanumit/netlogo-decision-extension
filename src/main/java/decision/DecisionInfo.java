package decision;

import java.util.Map;

/**
 * What a model file says about its decision head: the type ({@code <arch>.decision.type}, null for
 * a model that is not a native decision model) and Laya's question-and-options token budget ({@code
 * <arch>.decision.max_head_tokens}, 0 when absent).
 */
public record DecisionInfo(String type, long maxHeadTokens) {

  /** Reads the decision keys of GGUF metadata, see {@link GgufMetadata#read}. */
  public static DecisionInfo fromMetadata(Map<String, Object> meta) {
    if (!(meta.get("general.architecture") instanceof String arch)) {
      return new DecisionInfo(null, 0);
    }
    String prefix = arch + ".decision.";
    String type = meta.get(prefix + "type") instanceof String s ? s : null;
    long maxHead = 0;
    Object budget = meta.get(prefix + "max_head_tokens");
    if (budget instanceof Long n) {
      maxHead = n;
    } else if (budget instanceof String s) {
      try {
        maxHead = Long.parseLong(s.trim());
      } catch (NumberFormatException e) {
        maxHead = 0;
      }
    }
    return new DecisionInfo(type, Math.max(0, maxHead));
  }

  /** True for a Laya decision model. */
  public boolean isLaya() {
    return "laya".equals(type);
  }
}
