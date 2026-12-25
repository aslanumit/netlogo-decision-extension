"""The parts of simulate.py that do not need NetLogo."""

import argparse
import json
import signal
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tools.microsims import pipeline, simulate

CONFIG = pipeline.load_config(pipeline.ROOT / "experiments/micro-sims/config.yaml")


def settings(tmp_path, arm):
    (tmp_path / "export.json").write_text(json.dumps({"gguf": "/m/x.gguf"}))
    args = argparse.Namespace(run=tmp_path, rollouts=20, length=3, temperature=0.3)
    return simulate.constants(CONFIG, arm, args)


def test_arms_differ_only_in_how_the_sheep_choose(tmp_path):
    random, rollouts, model = (settings(tmp_path, a) for a in simulate.ARMS)
    assert random["sheep-brain"] == '"random"'
    assert rollouts["sheep-sim-num"] == 20 and rollouts["sheep-sim-length"] == 3
    assert model["decision-model"] == '"/m/x.gguf"'
    own = {"sheep-brain", "sheep-sim-num", "sheep-sim-length", "decision-model"}
    own |= {"decision-projector", "pick-temperature"}
    assert model["pick-temperature"] == 0.3 and random["pick-temperature"] == 0
    for arm in (rollouts, model):
        assert {k for k in arm if arm[k] != random.get(k)} <= own
        assert arm["wolf-brain"] == '"random"'
        assert arm["sheep-vision"] == CONFIG["world"]["vision"]


def test_settings_exist_in_the_model(tmp_path):
    widgets = ET.parse(pipeline.ROOT / CONFIG["model"]).getroot().find("widgets")
    names = {w.get("variable") for w in widgets}
    for arm in simulate.ARMS:
        assert set(settings(tmp_path, arm)) <= names


def test_seeds_are_apart_from_the_data_sets():
    bases = [s["seed_base"] for s in CONFIG["sets"].values()]
    assert min(abs(base - simulate.SEED_BASE) for base in bases) >= 10000


def test_seeds_can_be_moved_for_collecting(tmp_path):
    def setup(*seed):
        xml = simulate.experiment_xml({}, 5, 2, tmp_path, None, *seed)
        return ET.fromstring(xml.encode()).find("experiment/setup").text

    assert "random-seed (400000 + behaviorspace-run-number)" in setup()
    assert "random-seed (500000 + behaviorspace-run-number)" in setup(500000)


def test_experiment_waits_while_the_pause_file_exists(tmp_path):
    xml = simulate.experiment_xml({"collect?": "false"}, 5, 2, tmp_path)
    experiment = ET.fromstring(xml.encode()).find("experiment")
    assert experiment.get("timeLimit") == "5" and experiment.get("repetitions") == "2"
    go = experiment.find("go").text
    assert go.startswith(f'while [ file-exists? "{tmp_path}/pause" ]')
    assert go.endswith("]\ngo")


def test_collecting_only_adds_settings_of_the_model(tmp_path):
    widgets = ET.parse(pipeline.ROOT / CONFIG["model"]).getroot().find("widgets")
    extra = simulate.collection(CONFIG, tmp_path, 0.05)
    assert set(extra) <= {w.get("variable") for w in widgets}
    assert settings(tmp_path, "model")["collect?"] == "false"
    assert extra["collect?"] == "true" and extra["collect-species"] == '"sheep"'
    assert extra["collect-dir"] == f'"{tmp_path}"'


def test_a_smaller_world_keeps_the_density(tmp_path):
    model = pipeline.ROOT / CONFIG["model"]
    # 50 sheep and 50 wolves on 51 x 51 patches in the library's model
    same = {"initial-number-sheep": 50, "initial-number-wolves": 50}
    assert simulate.world_of(model, 51) == (25, same)
    half, animals = simulate.world_of(model, 35)
    assert half == 17 and set(animals.values()) == {24}
    for size in (34, 1):
        with pytest.raises(SystemExit):
            simulate.world_of(model, size)

    def setup(*world):
        xml = simulate.experiment_xml(animals, 5, 1, tmp_path, *world)
        return ET.fromstring(xml.encode()).find("experiment/setup").text.splitlines()

    assert setup(half)[0] == "resize-world -17 17 -17 17"
    assert setup(half)[1:] == setup()  # nothing else changes, the seed line included


def test_pause_freezes_only_a_waiting_run(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(simulate.os, "killpg", lambda group, n: sent.append((group, n)))
    pause = simulate.Pause(tmp_path, group=7)
    pause.update(False)
    assert not pause.request.exists()
    pause.update(True)
    pause.update(True)
    assert pause.request.exists() and sent == []  # the tick is still under way
    pause.waiting.touch()
    pause.update(True)
    pause.update(True)
    assert sent == [(7, signal.SIGSTOP)]
    pause.update(False)
    pause.update(False)
    assert sent == [(7, signal.SIGSTOP), (7, signal.SIGCONT)]
    assert not pause.request.exists() and not pause.waiting.exists()


def test_summary_of_a_table(tmp_path):
    header = ["[run number]", "x", "[step]", *simulate.METRICS]
    rows = [
        [1, 0, 1, 30, 10, 5, 2.0, 60, 40, 9, 10],
        [1, 0, 0, 10, 10, 5, 0, 0, 0, 0, 0],
        [1, 0, 2, 50, 20, 5, 4.0, 140, 70, 22, 20],
    ]
    file = Path(tmp_path / "t.csv")
    file.write_text(
        "BehaviorSpace\n"
        + "\n".join(",".join(f'"{x}"' for x in r) for r in [header, *rows])
        + '\n"1","0","3","7'  # a table can stop in the middle of a row
    )
    (r,) = simulate.summarize(simulate.read_table(file))
    assert r["ticks"] == 2 and r["sheep_at_the_end"] == 50 and r["seconds"] == 4.0
    assert r["sheep_efficiency"] == pytest.approx(2.0)
    assert r["escape_efficiency"] == pytest.approx(1.1)
    assert r["sheep"] == pytest.approx(40) and r["wolves"] == pytest.approx(15)
