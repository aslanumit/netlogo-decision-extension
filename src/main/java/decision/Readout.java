package decision;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.function.IntUnaryOperator;

/** Pure math and validation for turning label probabilities into decisions. */
public final class Readout {
  private Readout() {}

  private static final String LABELS_MESSAGE =
      "decision: labels must be a non-empty list of distinct strings.";

  /** Checks that labels is a non-empty list of distinct strings and returns it as strings. */
  public static List<String> validateLabels(List<?> raw) {
    if (raw == null || raw.isEmpty()) {
      throw new IllegalArgumentException(LABELS_MESSAGE);
    }
    List<String> labels = new ArrayList<>(raw.size());
    Set<String> seen = new HashSet<>();
    for (Object o : raw) {
      if (!(o instanceof String s) || s.isEmpty() || !seen.add(s)) {
        throw new IllegalArgumentException(LABELS_MESSAGE);
      }
      labels.add(s);
    }
    return labels;
  }

  /** Scales p so that it sums to 1; throws if the sum is not a positive finite number. */
  public static double[] normalize(double[] p) {
    double sum = 0;
    for (double v : p) {
      sum += v;
    }
    if (!(sum > 0) || Double.isInfinite(sum)) {
      throw new IllegalArgumentException(
          "decision: the label probabilities are all zero or not finite; cannot pick a label.");
    }
    double[] out = new double[p.length];
    for (int i = 0; i < p.length; i++) {
      out[i] = p[i] / sum;
    }
    return out;
  }

  /**
   * Index of the largest value. On exact ties, returns the {@code randomBelow(nTied)}-th tied index
   * in list order; {@code randomBelow} is only called when there is a tie.
   */
  public static int argmax(double[] p, IntUnaryOperator randomBelow) {
    double max = Double.NEGATIVE_INFINITY;
    for (double v : p) {
      max = Math.max(max, v);
    }
    int count = 0;
    for (double v : p) {
      if (v == max) {
        count++;
      }
    }
    int pick = count == 1 ? 0 : randomBelow.applyAsInt(count);
    for (int i = 0; i < p.length; i++) {
      if (p[i] == max && pick-- == 0) {
        return i;
      }
    }
    throw new IllegalArgumentException("decision: probabilities must not be empty or NaN.");
  }
}
