"""The Decision model's text settings and the experiment that compares its texts with prompts.py.

NetLogo itself is not run here: python -m tools.microsims.text_parity does that.
"""

import xml.etree.ElementTree as ET

from tools.microsims import pipeline, prompts, text_parity, textview

CONFIG = pipeline.load_config(pipeline.ROOT / "experiments/micro-sims/config.yaml")


def default(widget):
    """A widget's default value: a chooser stores the index of its choice."""
    if widget.tag == "chooser":
        return widget.findall("choice")[int(widget.get("current"))].get("value")
    return widget.get("on") or float(widget.get("default"))


def test_model_defaults_equal_the_config():
    widgets = ET.parse(pipeline.ROOT / CONFIG["model"]).getroot().find("widgets")
    found = {w.get("variable"): w for w in widgets if w.get("variable")}
    view = CONFIG["text_view"]
    assert (default(found["text-view?"]) == "true") == view["enabled"]
    assert (default(found["send-snapshot?"]) == "true") == prompts.sends_picture(CONFIG)
    for prefix, species in (("sheep", "sheep"), ("wolf", "wolves")):
        for name, key in (
            ("animals", "animal_limit"),
            ("facing", "facing"),
            ("grass-radius", "grass_radius"),
        ):
            assert default(found[f"{prefix}-text-{name}"]) == view[species][key]
        assert found[f"{prefix}-prompt-template"].text == CONFIG["prompt"][prefix]


def test_rule_values_equal_the_models_sliders():
    widgets = ET.parse(pipeline.ROOT / CONFIG["model"]).getroot().find("widgets")
    slider = {w.get("variable"): default(w) for w in widgets.findall("slider")}
    values = CONFIG["prompt"]["values"]
    assert values["sheep"]["grass-gain"] == slider["sheep-gain-from-food"]
    assert values["sheep"]["regrowth"] == slider["grass-regrowth-time"]
    assert values["wolves"]["wolf-gain-percent"] == 100 * slider["wolf-gain-from-food"]
    for species, prefix in (("sheep", "sheep"), ("wolves", "wolf")):
        threshold = slider[f"{prefix}-threshold"]
        assert values[species]["birth-energy"] == threshold
        cost = round(threshold * slider["newborn-energy"])
        assert values[species]["birth-cost"] == cost


def test_prompt_in_force():
    row = {"id": "a", "species": "sheep", "energy": "46", "heading": "0", "vision": "5"}
    row["view"] = {"offset": [0, 0], "wolves": [[1, 1, 180]], "sheep": [], "grass": [[0, 1]], "bare": []}  # fmt: skip
    text = prompts.build(row, CONFIG)
    assert "{" not in text and "picture" not in text
    assert "Above 70 energy you give birth, which costs you 7 energy." in text
    assert "(the 6 nearest of each are listed) and grass within 3.75 patches." in text
    assert "Wolves (ahead, right, facing): 1.0, 1.0, 180\n" in text
    assert text.endswith(f"Grass (ahead, right): 1.0, 0.0\n{textview.QUESTION}")
    wolf = prompts.build(row | {"species": "wolves"}, CONFIG)
    assert "{" not in wolf and "gain 70% of its energy" in wolf


def test_experiment_is_well_formed(tmp_path):
    root = ET.fromstring(text_parity.experiment_xml(CONFIG, tmp_path, 3).encode())
    names = {e.get("variable") for e in root.iter("enumeratedValueSet")}
    assert {"text-view?", "sheep-prompt-template", "wolf-text-facing"} <= names
    assert "repeat 3 [" in root.find("experiment/setup").text
