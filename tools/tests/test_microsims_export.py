"""The parts of export_gguf and evaluate_gguf that need neither MLX nor llama-server."""

import re

import pytest

from tools.microsims import evaluate_gguf, export_gguf, pipeline, prompts

CONFIG = pipeline.load_config(pipeline.ROOT / "experiments/micro-sims/config.yaml")


def test_adapter_names_map_to_the_base_tensors():
    assert (
        export_gguf.base_key("language_model.model.layers.3.mlp.up_proj")
        == "model.language_model.layers.3.mlp.up_proj.weight"
    )
    with pytest.raises(ValueError, match="outside the language model"):
        export_gguf.base_key("vision_tower.blocks.0.mlp.fc1")


def test_parity_gates():
    original = [[0.6, 0.3, 0.1]] * 19 + [[0.45, 0.4, 0.15]]
    same = evaluate_gguf.parity(original, original)
    assert same["passed"] and same["same_choice"] == 1.0
    assert same["largest_margin_where_different"] == 0.0

    one = evaluate_gguf.parity(original, original[:19] + [[0.4, 0.45, 0.15]])
    assert one["passed"] and one["same_choice"] == pytest.approx(0.95)
    assert one["largest_margin_where_different"] == pytest.approx(0.05)
    assert one["largest_difference"] == pytest.approx(0.05)

    two = evaluate_gguf.parity(
        original, original[:18] + [[0.4, 0.45, 0.15], [0.4, 0.45, 0.15]]
    )
    assert not two["passed"]
    shifted = evaluate_gguf.parity(
        original, [[a - 0.03, b + 0.03, c] for a, b, c in original]
    )
    assert not shifted["passed"]  # the same choices, but probabilities too far off


def test_export_uses_the_extensions_llama_cpp_release():
    installer = pipeline.ROOT / "src/main/java/decision/ServerInstaller.java"
    release = re.search(r'RELEASE = "(b\d+)"', installer.read_text()).group(1)
    assert f"/{release}/" in CONFIG["export"]["server"]
    assert f"llama.cpp-{release}/" in CONFIG["export"]["converter"]


def test_request_has_the_extensions_shape(tmp_path, monkeypatch):
    sent = {}

    def fake(url, payload=None, timeout=120):
        sent.update(payload)
        top = [{"id": i, "prob": p} for i, p in ((7, 0.1), (5, 0.3), (6, 0.1))]
        timings = {"cache_n": 250, "prompt_n": 200}
        return {"completion_probabilities": [{"top_probs": top}], "timings": timings}

    monkeypatch.setattr(evaluate_gguf, "http", fake)
    picture = tmp_path / "p.png"
    picture.write_bytes(b"png")
    p = evaluate_gguf.label_probabilities("u", "<m>", [5, 6, 7], picture, "Text?")
    assert p == pytest.approx([0.6, 0.2, 0.2])
    assert sent["prompt"]["prompt_string"] == "<m>Text?\nAnswer:"
    assert sent["prompt"]["multimodal_data"] == ["cG5n"]
    evaluate_gguf.label_probabilities("u", None, [5, 6, 7], None, "Text?")
    assert sent["prompt"] == "Text?\nAnswer:" and sent["cache_prompt"] is False
    evaluate_gguf.label_probabilities("u", None, [5, 6, 7], None, "Text?", 251)
    assert sent["cache_prompt"] is True
    with pytest.raises(RuntimeError, match="250 tokens reused"):
        evaluate_gguf.label_probabilities("u", None, [5, 6, 7], None, "Text?", 300)
    java = (pipeline.ROOT / "src/main/java/decision/LlamaClient.java").read_text()
    assert f"MIN_SHARED_CHARS = {evaluate_gguf.MIN_SHARED};" in java
    body = java[java.index("private static JsonObject labelRequest(") :]
    body = body[: body.index("return req;")]
    names = set(re.findall(r'\.?add\(\s*"([a-z_]+)"', body)) - {"temperature"}
    assert names == set(sent) - {"temperature"} | {"prompt_string", "multimodal_data"}


def test_shared_rules_end_before_the_animals_own_values():
    config = pipeline.load_config(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    row = {"id": "a", "species": "sheep", "energy": "46", "heading": "0", "vision": "5"}
    row["view"] = {"offset": [0, 0], "wolves": [], "sheep": [], "grass": [], "bare": []}
    text = prompts.build(row, config)
    shared = prompts.shared_rules(text, config, "sheep")
    assert text.startswith(shared + "Your energy: 46\n")
    assert shared.endswith("180 the opposite way.\n") and "{" not in shared
    assert len(shared) >= evaluate_gguf.MIN_SHARED
    own_first = config | {"prompt": config["prompt"] | {"sheep": "Energy {energy}."}}
    assert prompts.shared_rules("Energy 46.", own_first, "sheep") == ""


def test_written_answers_of_a_larger_model():
    from tools.microsims import evaluate_larger as larger

    assert larger.answered("Left.") == "left"
    assert larger.answered("**straight**") == "straight"
    assert larger.answered("upright") is None and larger.answered("") is None
    thoughts = "<|channel>thought\nleft is bare, so right?<channel|>Straight"
    assert larger.answered(thoughts, thinking=True) == "straight"
    assert larger.answered("<|channel>thought\nleft or right", thinking=True) is None
    assert larger.as_probabilities("right") == [0, 0, 1]
    assert larger.as_probabilities(None) == pytest.approx([1 / 3] * 3)


def test_gemini_request_and_answer(monkeypatch):
    from tools.microsims import evaluate_gemini as gemini

    body = gemini.request_of("gemini-decision-2", "The text.")
    assert body["input"] == "The text." and set(body) == {"model", "input", "questions"}
    assert list(body["questions"]["move"]["criteria"]) == ["left", "straight", "right"]
    given = {"left": 0.2, "right": 0.1, "straight": 0.7}
    answer = {
        "answers": {"move": {"type": "choice", "choice": "straight", "probabilities": given}},
        "usage": {"total_input_tokens": 520},
    }  # fmt: skip
    p, tokens = gemini.probabilities_of(answer)
    assert p == pytest.approx([0.2, 0.7, 0.1]) and tokens == 520
    given["left"] = 0.9
    with pytest.raises(ValueError, match="no probabilities"):
        gemini.probabilities_of(answer)
    monkeypatch.setenv("GEMINI_API_KEY", " abc\n")
    assert gemini.api_key() == "abc"
