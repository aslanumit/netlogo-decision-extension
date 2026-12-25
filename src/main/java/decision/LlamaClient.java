package decision;

import com.eclipsesource.json.Json;
import com.eclipsesource.json.JsonArray;
import com.eclipsesource.json.JsonObject;
import com.eclipsesource.json.JsonValue;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;

/** Minimal HTTP client for a local llama-server (JSON as pinned in spike/REPORT.md). */
public final class LlamaClient {
  private final HttpClient http =
      HttpClient.newBuilder()
          .version(HttpClient.Version.HTTP_1_1)
          .connectTimeout(Duration.ofSeconds(5))
          .build();
  private final String base;

  /** Shorter shared texts are read with every prompt: saving them would gain nothing. */
  static final int MIN_SHARED_CHARS = 400;

  /** How often a request is repeated when it did not start right after the shared text. */
  private static final int SHARED_RETRIES = 3;

  /** The server's saved state may end a few tokens before the end of the shared text. */
  private static final int SAVED_STATE_SLACK = 8;

  /** The shared text whose state the server holds, or null. */
  private String sharedText;

  /** The number of tokens of {@link #sharedText}. */
  private int sharedTokens;

  /** Requests in a row that reused more than the shared text. */
  private int overlaps;

  /** The shared text that this server cannot reuse, or null. */
  private String unusable;

  /** The id of the single question in a /v1/systemone request. */
  private static final String QUESTION_ID = "pick";

  public LlamaClient(int port) {
    this.base = "http://127.0.0.1:" + port;
  }

  /** Token ids of text (no special tokens). */
  public int[] tokenize(String text) throws IOException {
    JsonObject req =
        new JsonObject().add("content", text).add("add_special", false).add("parse_special", false);
    JsonArray tokens = post("/tokenize", req).get("tokens").asArray();
    int[] ids = new int[tokens.size()];
    for (int i = 0; i < ids.length; i++) {
      ids[i] = tokens.get(i).asInt();
    }
    return ids;
  }

  /** Probabilities of the given single-token labels as the next token, normalized to sum 1. */
  public double[] labelProbabilities(String prompt, int[] labelIds) throws IOException {
    return labelProbabilities(prompt, null, labelIds);
  }

  /**
   * Like {@link #labelProbabilities(String, int[])} for a prompt that starts with {@code shared}, a
   * text that many prompts have in common. The server reads a long shared text once, keeps the
   * model's state after it, and continues from there for every prompt.
   *
   * <p>The last digits of the probabilities depend on where the server starts reading. So that a
   * result never depends on what the server read before (for another turtle or another workspace),
   * only an answer that started right after the shared text counts. Otherwise the shared text is
   * read again and the request repeated; if that fails too, the whole prompt is read.
   */
  public double[] labelProbabilitiesAfter(String shared, String prompt, int[] labelIds)
      throws IOException {
    if (shared.length() < MIN_SHARED_CHARS || shared.equals(unusable)) {
      return labelProbabilities(prompt, labelIds);
    }
    if (!shared.equals(sharedText)) {
      overlaps = 0;
      readShared(shared);
    } else if (overlaps >= SHARED_RETRIES) {
      readShared(shared); // this model's prompts always overlap: go back before every request
    }
    for (int i = 0; i <= SHARED_RETRIES; i++) {
      JsonObject res = post("/completion", labelRequest(prompt, null, labelIds, true));
      int reused = timing(res, "cache_n");
      if (reused >= sharedTokens - SAVED_STATE_SLACK && reused <= sharedTokens) {
        overlaps = i == 0 && overlaps < SHARED_RETRIES ? 0 : overlaps;
        return labelProbabilities(res, labelIds);
      }
      if (i == 0 && reused > sharedTokens) {
        overlaps++;
      }
      readShared(shared);
    }
    unusable = shared;
    sharedText = null;
    return labelProbabilities(prompt, labelIds);
  }

  /** Makes the server read {@code shared} alone, so that it holds the state right after it. */
  private void readShared(String shared) throws IOException {
    JsonObject res =
        post(
            "/completion",
            new JsonObject().add("prompt", shared).add("n_predict", 0).add("cache_prompt", true));
    sharedTokens = timing(res, "cache_n") + timing(res, "prompt_n");
    sharedText = shared;
  }

  /** A token count from a /completion response's timings, or -1 if it has none. */
  private static int timing(JsonObject res, String name) {
    JsonValue timings = res.get("timings");
    return timings != null && timings.isObject() ? timings.asObject().getInt(name, -1) : -1;
  }

  /**
   * Like {@link #labelProbabilities(String, int[])}, with one picture when {@code imageBase64} is
   * not null. The prompt must then hold the server's media marker ({@link #mediaInfo()}) exactly
   * once, where the picture goes.
   */
  public double[] labelProbabilities(String prompt, String imageBase64, int[] labelIds)
      throws IOException {
    return labelProbabilities(
        post("/completion", labelRequest(prompt, imageBase64, labelIds, false)), labelIds);
  }

  private static JsonObject labelRequest(
      String prompt, String imageBase64, int[] labelIds, boolean cachePrompt) {
    JsonArray bias = new JsonArray();
    for (int id : labelIds) {
      bias.add(new JsonArray().add(id).add(100.0));
    }
    JsonObject req = new JsonObject();
    if (imageBase64 == null) {
      req.add("prompt", prompt);
    } else {
      req.add(
          "prompt",
          new JsonObject()
              .add("prompt_string", prompt)
              .add("multimodal_data", new JsonArray().add(imageBase64)));
    }
    req.add("n_predict", 1)
        .add("n_probs", labelIds.length)
        .add("post_sampling_probs", true)
        .add("samplers", new JsonArray().add("temperature"))
        .add("temperature", 1.0)
        .add("top_k", 0)
        .add("top_p", 1.0)
        .add("min_p", 0.0)
        .add("logit_bias", bias)
        .add("cache_prompt", cachePrompt);
    return req;
  }

  /** Reads the labels' probabilities from a /completion response. */
  private static double[] labelProbabilities(JsonObject res, int[] labelIds) throws IOException {
    JsonArray top;
    try {
      top =
          res.get("completion_probabilities")
              .asArray()
              .get(0)
              .asObject()
              .get("top_probs")
              .asArray();
    } catch (RuntimeException e) {
      throw new IOException("decision: unexpected /completion response: " + res, e);
    }
    double[] p = new double[labelIds.length];
    for (int i = 0; i < labelIds.length; i++) {
      boolean found = false;
      for (JsonValue v : top) {
        JsonObject entry = v.asObject();
        if (entry.getInt("id", -1) == labelIds[i]) {
          p[i] = entry.getDouble("prob", 0.0);
          found = true;
          break;
        }
      }
      if (!found) {
        throw new IOException(
            "decision: label token id " + labelIds[i] + " missing from the server response.");
      }
    }
    return Readout.normalize(p);
  }

  /** True if GET /v1/models lists {@code "decisions"} among the model's output modalities. */
  public boolean isDecisionModel() throws IOException {
    JsonObject res = get("/v1/models");
    try {
      JsonValue arch = res.get("data").asArray().get(0).asObject().get("architecture");
      if (arch == null || !arch.isObject()) {
        return false;
      }
      JsonValue outputs = arch.asObject().get("output_modalities");
      if (outputs == null || !outputs.isArray()) {
        return false;
      }
      for (JsonValue v : outputs.asArray()) {
        if (v.isString() && v.asString().equals("decisions")) {
          return true;
        }
      }
      return false;
    } catch (RuntimeException e) {
      throw new IOException("decision: unexpected /v1/models response: " + res, e);
    }
  }

  /** Whether the loaded model takes pictures, and the text that marks a picture's place. */
  public record MediaInfo(boolean vision, String marker) {}

  /** Reads {@code modalities.vision} and {@code media_marker} from GET /props. */
  public MediaInfo mediaInfo() throws IOException {
    JsonObject res = get("/props");
    try {
      JsonValue modalities = res.get("modalities");
      boolean vision =
          modalities != null
              && modalities.isObject()
              && modalities.asObject().getBoolean("vision", false);
      JsonValue marker = res.get("media_marker");
      return new MediaInfo(vision, marker != null && marker.isString() ? marker.asString() : "");
    } catch (RuntimeException e) {
      throw new IOException("decision: unexpected /props response: " + res, e);
    }
  }

  /** The path of the loaded model file, from GET /props. */
  public String modelPath() throws IOException {
    JsonObject res = get("/props");
    JsonValue path = res.get("model_path");
    if (path == null || !path.isString()) {
      throw new IOException("decision: /props has no model_path: " + res);
    }
    return path.asString();
  }

  /**
   * Probabilities of the labels as the answer to one {@code choice} question of a native decision
   * model (POST /v1/systemone), in label order, normalized to sum 1.
   */
  public double[] choiceProbabilities(String instructions, String state, List<String> labels)
      throws IOException {
    JsonObject criteria = new JsonObject();
    for (String label : labels) {
      criteria.add(label, Json.NULL);
    }
    JsonObject question =
        new JsonObject()
            .add("type", "choice")
            .add("instructions", instructions)
            .add("criteria", criteria);
    JsonObject req =
        new JsonObject()
            .add("state", state)
            .add("questions", new JsonObject().add(QUESTION_ID, question));
    JsonObject res = post("/v1/systemone", req);
    JsonObject probs;
    try {
      probs =
          res.get("answers").asObject().get(QUESTION_ID).asObject().get("probabilities").asObject();
    } catch (RuntimeException e) {
      throw new IOException("decision: unexpected /v1/systemone response: " + res, e);
    }
    double[] p = new double[labels.size()];
    for (int i = 0; i < p.length; i++) {
      JsonValue v = probs.get(labels.get(i));
      if (v == null || !v.isNumber()) {
        throw new IOException(
            "decision: label \"" + labels.get(i) + "\" missing from the /v1/systemone response.");
      }
      p[i] = v.asDouble();
    }
    return Readout.normalize(p);
  }

  /** True if GET /health answers 200. */
  public boolean healthy() {
    try {
      HttpRequest req =
          HttpRequest.newBuilder(URI.create(base + "/health"))
              .timeout(Duration.ofSeconds(5))
              .GET()
              .build();
      return http.send(req, HttpResponse.BodyHandlers.discarding()).statusCode() == 200;
    } catch (IOException e) {
      return false;
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      return false;
    }
  }

  private JsonObject get(String path) throws IOException {
    return send(
        path,
        HttpRequest.newBuilder(URI.create(base + path)).timeout(Duration.ofSeconds(30)).GET());
  }

  private JsonObject post(String path, JsonObject body) throws IOException {
    return send(
        path,
        HttpRequest.newBuilder(URI.create(base + path))
            .timeout(Duration.ofSeconds(120))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(body.toString(), StandardCharsets.UTF_8)));
  }

  private JsonObject send(String path, HttpRequest.Builder builder) throws IOException {
    HttpRequest req = builder.build();
    HttpResponse<String> res;
    try {
      res = http.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new IOException("decision: interrupted while calling " + path, e);
    }
    if (res.statusCode() != 200) {
      throw new IOException(
          "decision: llama-server "
              + path
              + " returned HTTP "
              + res.statusCode()
              + ": "
              + res.body());
    }
    try {
      return Json.parse(res.body()).asObject();
    } catch (RuntimeException e) {
      throw new IOException("decision: invalid JSON from llama-server " + path, e);
    }
  }
}
