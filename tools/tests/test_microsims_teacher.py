"""Tests for the offline teacher (teacher.py, teacher.c), its use in the data sets, and the guard
that keeps an existing collection when a new one fails."""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.microsims import dataset, pipeline, teacher

REFERENCE = Path(__file__).with_name("data") / "teacher_reference.json"
MODEL = (
    pipeline.ROOT
    / "demo/micro-sims/Wolf Sheep Predation - Micro-Sims Cognitive Model.nlogox"
)
MAIN_MODEL = pipeline.ROOT / "demo/micro-sims/Wolf Sheep Predation - Micro-Sims.nlogox"

needs_compiler = pytest.mark.skipif(
    teacher.compiler() is None, reason="needs a C compiler"
)


@pytest.fixture
def config(tmp_path):
    return {
        "data_dir": str(tmp_path),
        "threads": 4,
        "world": {"vision": 5, "death_penalty": -1000},
        "teacher": {
            "rollouts": 2, "length": 3, "discount": 0.8, "source": "offline", "offline_rollouts": 2000,
        },
        "labels": {"rule": "argmax", "tau": 1.0, "seed": 0},
        "prompt": {"sheep": "S", "wolf": "W", "values": {"sheep": {}, "wolves": {}}},
        "text_view": {
            "enabled": False,
            "sheep": {"animal_limit": 6, "grass_radius": 0},
            "wolves": {"animal_limit": 6, "grass_radius": 0},
        },
    }  # fmt: skip


def state(grass=(), **changes):
    """An animal in the middle of its patch, facing north, alone on bare ground."""
    visible = [
        [x, y] for x in range(-5, 6) for y in range(-5, 6) if x * x + y * y <= 25
    ]
    grass = [list(p) for p in grass]
    return {
        "is_sheep": True, "offset": [0.0, 0.0], "heading": 0.0, "energy": 30.0, "wolves": [], "sheep": [],
        "grass": grass, "bare": [p for p in visible if p not in grass],
    } | changes  # fmt: skip


# --- the rollouts ---


@needs_compiler
def test_teacher_matches_netlogo_on_collected_states(config):
    """80 states with the results of NetLogo's 400 rollouts per action (teacher.py --fixture)."""
    reference = json.loads(REFERENCE.read_text())
    rollouts = 20000
    solver = teacher.Teacher(config)
    for is_sheep in (True, False):
        chosen = [r for r in reference if r["state"]["is_sheep"] == is_sheep]
        assert len(chosen) == 40
        results = [
            solver.solve(r["state"], rollouts, teacher.seed_for(0, r["id"]))
            for r in chosen
        ]
        c = teacher.compare([r["netlogo"] for r in chosen], results, rollouts)
        assert c["z_count"] > 40
        assert abs(c["z_mean"]) < 0.3 and 0.75 < c["z_sd"] < 1.25
        assert c["z_largest"] < 5 and c["constant_difference"] < 1e-9
        assert c["death_share"] == pytest.approx(c["death_share_netlogo"], abs=0.01)


@needs_compiler
def test_compare_notices_a_wrong_rule(config, monkeypatch):
    """The check above has to fail if a rule differs: here grass gives 6 energy instead of 5."""
    monkeypatch.setattr(teacher, "SHEEP_GAIN", 6)
    chosen = [r for r in json.loads(REFERENCE.read_text()) if r["state"]["is_sheep"]]
    solver = teacher.Teacher(config)
    results = [solver.solve(r["state"], 5000, i) for i, r in enumerate(chosen)]
    c = teacher.compare([r["netlogo"] for r in chosen], results, 5000)
    assert c["z_sd"] > 2


@needs_compiler
def test_teacher_on_states_with_known_values(config):
    solver = teacher.Teacher(config)
    # nothing to eat, nobody around: three steps cost 1 + 0.8 + 0.64
    alone = solver.solve(state(), 100, 1)
    assert alone["q"] == pytest.approx([-2.44] * 3) and alone["death_share"] == [0] * 3
    assert alone["standard_error"] == pytest.approx([0] * 3, abs=1e-6)
    # it starves when its energy falls below 0: with 1 in the second step, with 3 not at all
    starving = solver.solve(state(energy=1.0), 100, 1)
    assert starving["q"] == pytest.approx([-1 - 800] * 3)
    assert starving["death_share"] == [1, 1, 1]
    assert solver.solve(state(energy=3.0), 100, 1)["death_share"] == [0, 0, 0]
    # one grass patch straight ahead: only "straight" lands on it in the first step. From
    # (0, 0) a turn of 30 degrees ends at (0.5, 0.87), which NetLogo rounds to the patch (1, 1).
    ahead = solver.solve(state(grass=[(0, 1)]), 100, 1)["q"]
    assert ahead[1] == pytest.approx(5 - 2.44) and ahead[2] == pytest.approx(-2.44)


@needs_compiler
def test_teacher_wolf_and_sheep_energy(config):
    config["teacher"]["length"] = 1
    solver = teacher.Teacher(config)
    meadow = state(grass=state()["bare"])
    assert solver.solve(meadow, 100, 1)["q"] == [4, 4, 4]
    # The wolf goes straight to (0, 1). The sheep starts there and moves away, so the wolf eats it
    # only if it acts first. Then the sheep still has its 50 energy: round(0.7 * 50) - 1 = 34.
    wolf = state(is_sheep=False, sheep=[[0.0, 1.0, 0.0]])
    q = solver.solve(wolf, 40000, 1)["q"]
    assert q[1] == pytest.approx(34 * 0.5 - 1 * 0.5, abs=0.5)
    assert q[2] == pytest.approx(-1)
    # the same meeting seen by the sheep: it is eaten if the wolf moves straight and acts first
    sheep = state(offset=[0.0, 0.0], heading=0.0, wolves=[[0.0, -1.0, 0.0]])
    result = solver.solve(sheep, 40000, 1)
    assert result["death_share"] == pytest.approx([1 / 6] * 3, abs=0.01)


@needs_compiler
def test_teacher_is_reproducible_and_checks_its_limits(config):
    rows = [
        {
            "id": f"1-{i}-7", "species": "sheep", "xcor": "3.2", "ycor": "-7.4", "heading": "33.5", "energy": "20",
            "view": {
                "offset": [0.2, -0.4], "wolves": [[2.0, 1.0, 200.0]], "sheep": [],
                "grass": [[0, 1]], "bare": [[0, 0], [1, 0]],
            },
        }
        for i in range(8)
    ]  # fmt: skip
    a = teacher.solve_rows(rows, config, 500)
    assert a == teacher.solve_rows(rows, {**config, "threads": 1}, 500)
    assert a[3] == teacher.solve_rows(rows[3:4], config, 500)[0]  # not by position
    assert a != teacher.solve_rows(rows, config, 500, seed=1)
    config["teacher"]["length"] = 5
    with pytest.raises(ValueError, match="edge of the cognitive model"):
        teacher.Teacher(config)
    config["teacher"]["length"] = 3
    with pytest.raises(ValueError, match="too many animals"):
        teacher.Teacher(config).solve(state(sheep=[[1.0, 1.0, 0.0]] * 600), 1, 0)


def test_state_uses_the_full_position():
    row = {
        "id": "1-2-3", "species": "wolves", "xcor": "-7.50004", "ycor": "2.5", "heading": "10", "energy": "9",
        "view": {"offset": [0.5, -0.5], "wolves": [], "sheep": [], "grass": [], "bare": [[0, 0]]},
    }  # fmt: skip
    s = teacher.state_of(row)
    assert s["offset"] == pytest.approx([0.49996, -0.5]) and not s["is_sheep"]
    with pytest.raises(ValueError, match="without the view column"):
        teacher.state_of(row | {"view": None})


def test_rule_values_are_those_of_the_models():
    default = {
        name: float(value)
        for value, name in re.findall(
            r'default="([-0-9.]+)" variable="([^"]*)"', MAIN_MODEL.read_text()
        )
    }
    assert default["sheep-gain-from-food"] == teacher.SHEEP_GAIN
    assert default["wolf-gain-from-food"] == teacher.WOLF_GAIN
    code = MODEL.read_text()
    assert code.count(f"set energy {teacher.OTHERS_ENERGY}\n") == 2


# --- the data sets ---


def collected_row():
    return {
        "id": "1-60-7", "species": "sheep", "picture": "/img/a.png", "text": "t", "run": 1, "tick": 60,
        "energy": "30", "xcor": "4", "ycor": "4", "heading": "0", "vision": "5", "sheep_sim_num": "3", "wolf_sim_num": "1",
        "behaviour_label": "left", "view": {**state(grass=[(0, 1)]), "offset": [0.0, 0.0]},
        "rewards_left": [9.0, 9.0], "rewards_straight": [0.0, 0.0], "rewards_right": [0.0, 0.0],
    }  # fmt: skip


@needs_compiler
def test_dataset_takes_the_offline_values(config):
    row = collected_row()
    (values,) = dataset.teacher_values([row], config, "sheep")
    r = dataset.record(row, config, values)
    assert r["best"] == ["straight"] == [r["label"]] and not r["death"]
    assert r["q"][1] == pytest.approx(5 - 2.44) and r["death_share"] == [0, 0, 0]
    config["teacher"]["source"] = "netlogo"
    (values,) = dataset.teacher_values([row], config, "sheep")
    before = dataset.record(row, config, values)
    assert before["label"] == "left" and "death_share" not in before
    assert before == dataset.record(row, config)
    config["teacher"]["source"] = {"sheep": "offline", "wolves": "netlogo"}
    assert "death_share" in dataset.teacher_values([row], config, "sheep")[0]
    assert "death_share" not in dataset.teacher_values([row], config, "wolves")[0]
    config["labels"]["rule"] = {"sheep": "argmax", "wolves": "no such rule"}
    assert dataset.record(row, config, values)["label"] == "left"
    with pytest.raises(ValueError, match="unknown label rule"):
        dataset.record(row | {"species": "wolves"}, config, values)
    config["teacher"]["source"] = "elsewhere"
    with pytest.raises(ValueError, match=r"unknown teacher\.source"):
        dataset.teacher_values([row], config, "sheep")


def test_a_proposal_changes_only_its_keys_and_needs_its_own_folder(tmp_path):
    base, proposal = tmp_path / "config.yaml", tmp_path / "proposal.yaml"
    base.write_text("a: {x: 1, y: {p: 1, q: 2}}\nb: [1, 2]\n")
    proposal.write_text("a: {y: {q: 3}}\nb: [5]\ndatasets_dir: other\n")
    config = pipeline.load_config(base, proposal)
    assert config == {
        "a": {"x": 1, "y": {"p": 1, "q": 3}}, "b": [5], "datasets_dir": "other",
    }  # fmt: skip
    assert pipeline.load_config(base) == {
        "a": {"x": 1, "y": {"p": 1, "q": 2}},
        "b": [1, 2],
    }
    assert dataset.output_folder(tmp_path, config, proposal) == tmp_path / "other"
    assert dataset.output_folder(tmp_path, {}, None) == tmp_path / "datasets"
    for name in ({}, {"datasets_dir": "datasets"}, {"datasets_dir": "./datasets/"}):
        with pytest.raises(SystemExit):
            dataset.output_folder(tmp_path, name, proposal)


# --- a failed collection keeps the set that was there ---

ROW = "1-50-7,1,50,7,sheep,20,0,0,0,5,-1000,3,1,micro-sims,1,3,random,1,3,left,{picture},text,[1],[1],[1],[[0 0] [] [] [] [[0 0]]]\n"
# Stands in for netlogo-headless.sh: reads the output folder from the experiment file.
FAKE_NETLOGO = """#!{python}
import pathlib, sys
out = pathlib.Path(sys.argv[sys.argv.index("--setup-file") + 1]).parent
mode = pathlib.Path({mode!r}).read_text()
if mode == "crash":
    (out / "rows-1.csv").write_text("half a ro")
    sys.exit(1)
runs = 1 if mode == "one episode" else 2
(out / "table.csv").write_text('"x"\\n"[run number]","[step]"\\n' + "".join(f'"{{i + 1}}","200"\\n' for i in range(runs)))
if mode != "no rows":
    picture = out / "img" / "a.png"
    if mode != "no picture":
        picture.write_bytes(b"png")
    (out / "rows-1.csv").write_text({row!r}.format(picture=picture))
"""


@pytest.fixture
def collection(tmp_path, monkeypatch):
    mode = tmp_path / "mode"
    netlogo = tmp_path / "netlogo"
    netlogo.write_text(
        FAKE_NETLOGO.format(python=sys.executable, mode=str(mode), row=ROW)
    )
    netlogo.chmod(0o755)
    (tmp_path / "model.nlogox").write_text("")
    monkeypatch.setattr(pipeline, "install_extension", lambda model: None)
    config = {
        "netlogo": str(netlogo), "java_home": "/java", "model": str(tmp_path / "model.nlogox"),
        "data_dir": str(tmp_path / "data"), "world": {"vision": 5, "death_penalty": -1000},
        "snapshot": {"animal_shapes": "library", "orientation": "north-up", "highlight": "none"},
        "prompt": {"sheep": "s", "wolf": "w"}, "teacher": {"rollouts": 1, "length": 3},
        "episodes": {"behaviour_rollouts": [1, 3], "behaviour_length": 3, "collect_from_tick": 50},
        "sets": {"val": {"seed_base": 1, "repetitions": 1, "ticks": 200, "collect_probability": 0.1}},
    }  # fmt: skip

    def run(how):
        mode.write_text(how)
        return pipeline.run_collection(config, "val", "sheep")

    return config, run, tmp_path / "data/sets/val"


@pytest.mark.parametrize(
    "how, error",
    [
        ("crash", Exception),
        ("one episode", RuntimeError),
        ("no rows", RuntimeError),
        ("no picture", RuntimeError),
    ],
)
def test_a_failed_collection_keeps_the_old_set(collection, how, error):
    _, run, folder = collection
    run("fine")
    (folder / "sheep/marker").write_text("the first set")
    with pytest.raises(error):
        run(how)
    assert (folder / "sheep/marker").read_text() == "the first set"
    assert len(pipeline.read_rows(folder / "sheep")) == 1
    assert sorted(p.name.split("-")[0] for p in folder.iterdir()) == [
        "sheep",
        "sheep.failed",
    ]


def test_a_new_collection_keeps_the_old_set_beside_it(collection):
    _, run, folder = collection
    run("fine")
    (folder / "sheep/marker").write_text("the first set")
    out = run("fine")
    assert out == (folder / "sheep").resolve() and not (out / "marker").exists()
    (previous,) = folder.glob("sheep.previous-*")
    assert (previous / "marker").read_text() == "the first set"


def test_a_missing_part_stops_the_collection_before_the_old_set_is_touched(
    collection, monkeypatch
):
    config, run, folder = collection
    run("fine")

    def no_jar(model):
        raise FileNotFoundError("decision.jar missing")

    monkeypatch.setattr(pipeline, "install_extension", no_jar)
    with pytest.raises(FileNotFoundError):
        run("fine")
    monkeypatch.setattr(pipeline, "install_extension", lambda model: None)
    config["netlogo"] = "/nowhere/netlogo"
    with pytest.raises(FileNotFoundError):
        run("fine")
    assert [p.name for p in folder.iterdir()] == ["sheep"]
    assert len(pipeline.read_rows(folder / "sheep")) == 1
