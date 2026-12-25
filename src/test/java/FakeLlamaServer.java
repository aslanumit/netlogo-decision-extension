import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * JDK-only stand-in for llama-server. Run standalone with {@code java FakeLlamaServer.java --port
 * N}; unknown arguments are ignored.
 */
public final class FakeLlamaServer {
  private final HttpServer server;
  private final String modelPath;
  private final boolean decision;
  private final boolean vision;
  private volatile String lastPrompt = "";
  private volatile String lastImage = "";
  private volatile String lastCompletionBody = "";
  private volatile String lastInstructions = "";
  private volatile String lastState = "";
  private volatile List<String> lastLabels = List.of();

  /** How this fake reuses text it has read; a token is a character here. */
  public enum Reuse {
    /** Only up to the end of the last text read alone (n_predict 0), like a hybrid model. */
    SAVED_STATE,
    /** As far as the prompt equals the one before, like a pure attention model. */
    OVERLAP,
    /** Not at all. */
    NONE
  }

  private volatile Reuse reuse = Reuse.SAVED_STATE;
  private String savedText; // the last text read alone, while the server still holds its state
  private String readBefore = "";
  private int completions;

  /** The media marker this fake reports in /props and expects in prompts with a picture. */
  public static final String MEDIA_MARKER = "<__media_fake__>";

  private FakeLlamaServer(HttpServer server, String modelPath, boolean decision, boolean vision) {
    this.server = server;
    this.modelPath = modelPath;
    this.decision = decision;
    this.vision = vision;
  }

  public static FakeLlamaServer start(int port) throws IOException {
    return start(port, new String[0]);
  }

  /**
   * Starts a fake on {@code port} (0 for any). {@code modelArgs} are llama-server arguments: the
   * value after {@code -m} is reported by /props, and a value after {@code -m} or {@code -hf} whose
   * last path part contains "decision" makes this a native decision model (/v1/models lists
   * "decisions" and /v1/systemone answers). With {@code --mmproj <file>} the fake takes one picture
   * per /completion request.
   */
  public static FakeLlamaServer start(int port, String... modelArgs) throws IOException {
    String path = "";
    boolean decision = false;
    boolean vision = false;
    for (int i = 0; i + 1 < modelArgs.length; i++) {
      if (modelArgs[i].equals("--mmproj")) {
        vision = true;
      }
      if (modelArgs[i].equals("-m")) {
        path = modelArgs[i + 1];
      }
      if ((modelArgs[i].equals("-m") || modelArgs[i].equals("-hf"))
          && modelArgs[i + 1]
              .substring(modelArgs[i + 1].lastIndexOf('/') + 1)
              .contains("decision")) {
        decision = true;
      }
    }
    HttpServer s =
        HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), port), 0);
    FakeLlamaServer f = new FakeLlamaServer(s, path, decision, vision);
    s.createContext("/health", ex -> f.reply(ex, 200, "{\"status\":\"ok\"}"));
    s.createContext("/tokenize", ex -> f.reply(ex, 200, f.tokenize(readBody(ex))));
    s.createContext("/completion", ex -> f.completion(ex, readBody(ex)));
    s.createContext("/v1/models", ex -> f.reply(ex, 200, f.models()));
    s.createContext("/props", ex -> f.reply(ex, 200, f.props()));
    s.createContext("/v1/systemone", ex -> f.systemOne(ex, readBody(ex)));
    s.start();
    return f;
  }

  public void reuse(Reuse how) {
    reuse = how;
  }

  /** The number of /completion requests so far, those that only read a text included. */
  public synchronized int completions() {
    return completions;
  }

  /** How many tokens of the prompt the server does not have to read again. */
  private synchronized int reused(String prompt, boolean cachePrompt, boolean readOnly) {
    completions++;
    int n = 0;
    if (cachePrompt && reuse == Reuse.SAVED_STATE) {
      if (prompt.equals(readBefore)) {
        n = prompt.length() - 1;
      } else if (savedText != null && prompt.startsWith(savedText)) {
        n = savedText.length();
      }
    } else if (cachePrompt && reuse == Reuse.OVERLAP) {
      while (n < prompt.length() - 1
          && n < readBefore.length()
          && prompt.charAt(n) == readBefore.charAt(n)) {
        n++;
      }
    }
    if (readOnly) {
      savedText = prompt;
    } else if (n == 0) {
      savedText = null;
    }
    readBefore = prompt;
    return n;
  }

  public int port() {
    return server.getAddress().getPort();
  }

  public String lastPrompt() {
    return lastPrompt;
  }

  /** The base64 picture of the last /completion request, or "" if it had none. */
  public String lastImage() {
    return lastImage;
  }

  /** The body of the last /completion request, as received. */
  public String lastCompletionBody() {
    return lastCompletionBody;
  }

  public String lastInstructions() {
    return lastInstructions;
  }

  /** The criteria keys (labels) of the last /v1/systemone request, in order. */
  public List<String> lastLabels() {
    return lastLabels;
  }

  public String lastState() {
    return lastState;
  }

  public String modelPath() {
    return modelPath;
  }

  private String props() {
    return "{\"model_path\":"
        + quote(modelPath)
        + ",\"modalities\":{\"vision\":"
        + vision
        + ",\"audio\":false},\"media_marker\":"
        + quote(MEDIA_MARKER)
        + "}";
  }

  private String models() {
    return "{\"object\":\"list\",\"data\":[{\"id\":\"fake\",\"object\":\"model\","
        + "\"architecture\":{\"input_modalities\":[\"text\"],\"output_modalities\":[\""
        + (decision ? "decisions" : "text")
        + "\"]}}]}";
  }

  /**
   * One choice question: probabilities (i+1)/total in criteria order, equal if the state contains
   * TIE, the last label left out if it contains DROP, HTTP 400 if it contains REJECT, HTTP 501 if
   * this is not a decision model.
   */
  private void systemOne(HttpExchange ex, String body) throws IOException {
    if (!decision) {
      reply(ex, 501, "{\"error\":{\"code\":501,\"message\":\"not a decision model\"}}");
      return;
    }
    String state = stringField(body, "state");
    lastState = state;
    lastInstructions = stringField(body, "instructions");
    if (state.contains("REJECT")) {
      reply(
          ex,
          400,
          "{\"error\":{\"code\":400,\"message\":\"this model answers exactly one question\"}}");
      return;
    }
    String questionId = objectKeys(body, "questions").get(0);
    List<String> labels = objectKeys(body, "criteria");
    lastLabels = List.copyOf(labels);
    boolean tie = state.contains("TIE");
    int n = labels.size();
    double total = tie ? n : n * (n + 1) / 2.0;
    StringBuilder probs = new StringBuilder();
    for (int i = 0; i < n; i++) {
      if (state.contains("DROP") && i == n - 1) {
        continue;
      }
      probs
          .append(probs.length() > 0 ? "," : "")
          .append(quote(labels.get(i)))
          .append(String.format(Locale.ROOT, ":%.17g", (tie ? 1.0 : i + 1.0) / total));
    }
    reply(
        ex,
        200,
        "{\"model\":\"fake\",\"answers\":{"
            + quote(questionId)
            + ":{\"type\":\"choice\",\"choice\":"
            + quote(labels.get(n - 1))
            + ",\"probabilities\":{"
            + probs
            + "},\"confidence\":0.5}},\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}");
  }

  /** The keys of the first JSON object that is the value of field {@code name}, in order. */
  private static List<String> objectKeys(String json, String name) {
    Matcher m = Pattern.compile("\"" + name + "\"\\s*:\\s*\\{").matcher(json);
    List<String> keys = new ArrayList<>();
    if (!m.find()) {
      return keys;
    }
    int i = m.end();
    int depth = 0;
    while (i < json.length()) {
      char c = json.charAt(i);
      if (c == '"') {
        int[] end = new int[1];
        String s = unescape(json, i + 1, end);
        int j = end[0] + 1;
        while (j < json.length() && Character.isWhitespace(json.charAt(j))) {
          j++;
        }
        if (depth == 0 && j < json.length() && json.charAt(j) == ':') {
          keys.add(s);
        }
        i = end[0] + 1;
        continue;
      }
      if (c == '{' || c == '[') {
        depth++;
      } else if (c == '}' || c == ']') {
        if (depth == 0) {
          break;
        }
        depth--;
      }
      i++;
    }
    return keys;
  }

  private static String quote(String s) {
    StringBuilder sb = new StringBuilder("\"");
    for (char c : s.toCharArray()) {
      switch (c) {
        case '"' -> sb.append("\\\"");
        case '\\' -> sb.append("\\\\");
        case '\n' -> sb.append("\\n");
        case '\t' -> sb.append("\\t");
        case '\r' -> sb.append("\\r");
        default -> {
          if (c < 0x20) {
            sb.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
          } else {
            sb.append(c);
          }
        }
      }
    }
    return sb.append('"').toString();
  }

  public void stop() {
    server.stop(0);
  }

  public static void main(String[] args) throws IOException {
    int port = 0;
    for (int i = 0; i + 1 < args.length; i++) {
      if (args[i].equals("--port")) {
        port = Integer.parseInt(args[i + 1]);
      }
    }
    FakeLlamaServer f = start(port, args);
    String dir = System.getenv("FAKE_LLAMA_PID_DIR");
    if (dir != null && !dir.isEmpty()) {
      Files.writeString(Path.of(dir, Long.toString(ProcessHandle.current().pid())), "");
    }
    System.out.println("FakeLlamaServer listening on port " + f.port());
  }

  /**
   * Writes a GGUF file with the given metadata and no tensors: a String as type 8, a Long or
   * Integer as uint32 (type 4), a List of Strings as an array of strings (type 9).
   */
  public static void writeGguf(Path file, Map<String, Object> kv) throws IOException {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    out.write(new byte[] {'G', 'G', 'U', 'F'});
    writeLe(out, 3, 4); // version
    writeLe(out, 0, 8); // tensor count
    writeLe(out, kv.size(), 8);
    for (Map.Entry<String, Object> e : kv.entrySet()) {
      writeGgufString(out, e.getKey());
      Object v = e.getValue();
      if (v instanceof String s) {
        writeLe(out, 8, 4);
        writeGgufString(out, s);
      } else if (v instanceof Long || v instanceof Integer) {
        writeLe(out, 4, 4);
        writeLe(out, ((Number) v).longValue(), 4);
      } else if (v instanceof List<?> list) {
        writeLe(out, 9, 4);
        writeLe(out, 8, 4);
        writeLe(out, list.size(), 8);
        for (Object item : list) {
          writeGgufString(out, (String) item);
        }
      } else {
        throw new IllegalArgumentException("unsupported GGUF test value: " + v);
      }
    }
    Files.createDirectories(file.toAbsolutePath().getParent());
    Files.write(file, out.toByteArray());
  }

  private static void writeGgufString(ByteArrayOutputStream out, String s) {
    byte[] b = s.getBytes(StandardCharsets.UTF_8);
    writeLe(out, b.length, 8);
    out.write(b, 0, b.length);
  }

  private static void writeLe(ByteArrayOutputStream out, long v, int n) {
    for (int i = 0; i < n; i++) {
      out.write((int) (v >>> (8 * i)) & 0xFF);
    }
  }

  private static String readBody(HttpExchange ex) throws IOException {
    return new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
  }

  private void reply(HttpExchange ex, int status, String body) throws IOException {
    byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
    ex.getResponseHeaders().set("Content-Type", "application/json");
    ex.sendResponseHeaders(status, bytes.length);
    try (OutputStream os = ex.getResponseBody()) {
      os.write(bytes);
    }
  }

  private String tokenize(String body) {
    String content = stringField(body, "content");
    int[] cps = content.codePoints().toArray();
    List<Integer> ids = new ArrayList<>();
    for (int i = 0; i < cps.length; i++) {
      if (cps[i] == ' ' && i + 1 < cps.length) {
        ids.add(cps[++i] + 100000);
      } else {
        ids.add(cps[i]);
      }
    }
    StringBuilder sb = new StringBuilder("{\"tokens\":[");
    for (int i = 0; i < ids.size(); i++) {
      sb.append(i > 0 ? "," : "").append(ids.get(i));
    }
    return sb.append("]}").toString();
  }

  /**
   * Probabilities (i+1)/total in label order, equal if the prompt contains TIE, the last label left
   * out if it contains DROP. The prompt is a string, or an object with {@code prompt_string} and
   * one base64 picture in {@code multimodal_data}. With a picture the order of the probabilities is
   * reversed, so that tests can tell that it arrived. A picture is refused (HTTP 400) when the fake
   * was started without {@code --mmproj}, and when the prompt does not hold the media marker
   * exactly once.
   */
  private void completion(HttpExchange ex, String body) throws IOException {
    lastCompletionBody = body;
    String prompt = stringField(body, "prompt");
    String image = "";
    if (Pattern.compile("\"prompt\"\\s*:\\s*\\{").matcher(body).find()) {
      prompt = stringField(body, "prompt_string");
      Matcher im = Pattern.compile("\"multimodal_data\"\\s*:\\s*\\[\\s*\"([^\"]*)\"").matcher(body);
      image = im.find() ? im.group(1) : "";
    }
    boolean readOnly = Pattern.compile("\"n_predict\"\\s*:\\s*0\\b").matcher(body).find();
    boolean cachePrompt = Pattern.compile("\"cache_prompt\"\\s*:\\s*true").matcher(body).find();
    int cached = reused(prompt, cachePrompt, readOnly);
    String timings =
        String.format(
            Locale.ROOT,
            "\"timings\":{\"cache_n\":%d,\"prompt_n\":%d}",
            cached,
            prompt.length() - cached);
    if (readOnly) {
      reply(ex, 200, "{\"content\":\"\"," + timings + "}");
      return;
    }
    lastPrompt = prompt;
    lastImage = image;
    if (!image.isEmpty()) {
      if (!vision) {
        reply(
            ex,
            400,
            "{\"error\":{\"code\":400,\"message\":\"image input is not supported - hint: if this is"
                + " unexpected, you may need to provide the mmproj\"}}");
        return;
      }
      int first = prompt.indexOf(MEDIA_MARKER);
      if (first < 0 || prompt.indexOf(MEDIA_MARKER, first + 1) >= 0) {
        reply(
            ex,
            400,
            "{\"error\":{\"code\":400,\"message\":\"number of media markers in the prompt does not"
                + " match the number of media\"}}");
        return;
      }
    }
    boolean reversed = !image.isEmpty();
    List<Integer> ids = new ArrayList<>();
    Matcher m =
        Pattern.compile("\\[\\s*(\\d+)\\s*,").matcher(body.substring(body.indexOf("logit_bias")));
    while (m.find()) {
      ids.add(Integer.parseInt(m.group(1)));
    }
    boolean tie = prompt.contains("TIE");
    boolean drop = prompt.contains("DROP");
    int n = ids.size();
    double total = tie ? n : n * (n + 1) / 2.0;
    List<double[]> entries = new ArrayList<>(); // {id, prob}
    for (int i = 0; i < n; i++) {
      if (drop && i == n - 1) {
        continue;
      }
      entries.add(new double[] {ids.get(i), (tie ? 1.0 : reversed ? n - i : i + 1.0) / total});
    }
    entries.sort((a, b) -> Double.compare(b[1], a[1])); // the real server sorts by probability
    StringBuilder top = new StringBuilder();
    for (double[] e : entries) {
      top.append(top.length() > 0 ? "," : "")
          .append(String.format(Locale.ROOT, "{\"id\":%d,\"prob\":%.17g}", (int) e[0], e[1]));
    }
    int first = entries.isEmpty() ? 0 : (int) entries.get(0)[0];
    double firstProb = entries.isEmpty() ? 0 : entries.get(0)[1];
    reply(
        ex,
        200,
        String.format(
            Locale.ROOT,
            "{\"content\":\"x\",\"completion_probabilities\":[{\"id\":%d,\"token\":\"x\",\"prob\":%.17g,"
                + "\"top_probs\":[%s]}],%s}",
            first,
            firstProb,
            top,
            timings));
  }

  /** Extracts and unescapes a top-level JSON string field. */
  private static String stringField(String json, String name) {
    Matcher m = Pattern.compile("\"" + name + "\"\\s*:\\s*\"").matcher(json);
    if (!m.find()) {
      return "";
    }
    return unescape(json, m.end(), new int[1]);
  }

  /**
   * Unescapes the JSON string whose content starts at {@code start}; {@code end[0]} is set to the
   * index of its closing quote.
   */
  private static String unescape(String json, int start, int[] end) {
    StringBuilder sb = new StringBuilder();
    int i = start;
    for (; i < json.length(); i++) {
      char c = json.charAt(i);
      if (c == '"') {
        break;
      }
      if (c != '\\') {
        sb.append(c);
        continue;
      }
      char e = json.charAt(++i);
      switch (e) {
        case 'n' -> sb.append('\n');
        case 't' -> sb.append('\t');
        case 'r' -> sb.append('\r');
        case 'b' -> sb.append('\b');
        case 'f' -> sb.append('\f');
        case 'u' -> {
          sb.append((char) Integer.parseInt(json.substring(i + 1, i + 5), 16));
          i += 4;
        }
        default -> sb.append(e);
      }
    }
    end[0] = i;
    return sb.toString();
  }
}
