package decision;

import java.util.List;

/**
 * A cautious check that llama-server will not cut a Laya question or its options. b11960's
 * fill_task_laya cuts each option to {@link #MAX_OPTION_TOKENS} tokens, shrinks the options when
 * they and a reserve of {@link #RESERVED} tokens exceed the model's max_head_tokens, and cuts the
 * question to what the options leave. Counts here come from /tokenize of each text alone, so each
 * item gets a safety margin of {@link #MARGIN} tokens for the separators of the real prompt.
 */
public final class LayaBudget {
  /** Tokens per option before b11960 cuts it ({@code max_option_tokens}, server-decision.h). */
  public static final int MAX_OPTION_TOKENS = 48;

  /** Tokens b11960 keeps free when it checks the options against max_head_tokens. */
  public static final int RESERVED = 16;

  /** Safety margin per item (the question and each option). */
  public static final int MARGIN = 2;

  private LayaBudget() {}

  /**
   * Throws if the question ({@code questionTokens}) or the options ({@code optionTokens}, one per
   * label) might be cut by a model with this {@code maxHeadTokens}.
   */
  public static void check(
      int questionTokens, int[] optionTokens, List<String> labels, long maxHeadTokens) {
    for (int i = 0; i < optionTokens.length; i++) {
      if (optionTokens[i] + MARGIN > MAX_OPTION_TOKENS) {
        throw new IllegalArgumentException(
            "decision: label \""
                + labels.get(i)
                + "\" is "
                + optionTokens[i]
                + " tokens; this model allows at most "
                + (MAX_OPTION_TOKENS - MARGIN)
                + " tokens per label ("
                + MAX_OPTION_TOKENS
                + " less a safety margin of "
                + MARGIN
                + ").");
      }
    }
    long needed = (long) questionTokens + MARGIN + RESERVED;
    for (int o : optionTokens) {
      needed += o + 1 + MARGIN; // + 1 for the marker token before each option
    }
    if (needed > maxHeadTokens) {
      throw new IllegalArgumentException(
          "decision: the context and labels need "
              + needed
              + " tokens including a safety margin, but this model allows "
              + maxHeadTokens
              + " for them. Shorten the context or the labels.");
    }
  }
}
