"""Tests for the micro-sims data pipeline: BehaviorSpace files, rows, targets and labels."""

import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.microsims import dataset, labels, pipeline, reliability

CONFIG = {
    "world": {"vision": 5, "death_penalty": -1000},
    "snapshot": {
        "animal_shapes": "library",
        "orientation": "north-up",
        "highlight": "red arrow",
    },
    "prompt": {"sheep": 'You are a sheep.\nSay "left".', "wolf": "You are a wolf."},
    "teacher": {"rollouts": 50, "length": 3},
    "episodes": {
        "behaviour_rollouts": [1, 3, 10],
        "behaviour_length": 3,
        "collect_from_tick": 50,
    },
    "sets": {
        "sample": {
            "seed_base": 900000,
            "repetitions": 2,
            "ticks": 200,
            "collect_probability": 0.01,
        }
    },
}


def constants(xml_text):
    root = ET.fromstring(xml_text)
    sets = root.find("experiment").find("constants").findall("enumeratedValueSet")
    return {s.get("variable"): s.find("value").get("value") for s in sets}


def test_netlogo_string_escapes():
    assert pipeline.netlogo_string('a "b"\nc\\d') == '"a \\"b\\"\\nc\\\\d"'


def test_experiment_for_sheep():
    text = pipeline.experiment_xml(CONFIG, "sample", "sheep", Path("/out/dir"))
    root = ET.fromstring(text)
    exp = root.find("experiment")
    assert exp.get("repetitions") == "2" and exp.get("timeLimit") == "200"
    assert (
        exp.find("setup").text
        == "random-seed (900000 + behaviorspace-run-number)\nsetup"
    )
    assert exp.find("postRun").text == "file-close-all"
    c = constants(text)
    assert c["sheep-brain"] == '"micro-sims"' and c["wolf-brain"] == '"random"'
    assert (
        c["animal-shapes"] == '"library"' and c["snapshot-orientation"] == '"north-up"'
    )
    assert c["collect-species"] == '"sheep"' and c["collect?"] == "true"
    assert c["sheep-vision"] == "5" and c["wolf-death-penalty"] == "-1000"
    assert c["teacher-rollouts"] == "50" and c["collect-dir"] == '"/out/dir"'
    assert c["sheep-prompt-template"] == '"You are a sheep.\\nSay \\"left\\"."'
    assert (
        c["wolf-prompt-template"] == '"You are a wolf."'
        and c["highlight-self"] == '"red arrow"'
    )
    varied = exp.find("subExperiments").find("subExperiment").find("enumeratedValueSet")
    assert varied.get("variable") == "sheep-sim-num"
    assert [v.get("value") for v in varied.findall("value")] == ["1", "3", "10"]


def test_experiment_for_wolves_and_set_override():
    config = {
        **CONFIG,
        "sets": {"sample": {**CONFIG["sets"]["sample"], "teacher_rollouts": 200}},
    }
    text = pipeline.experiment_xml(config, "sample", "wolves", Path("/out"))
    c = constants(text)
    assert c["wolf-brain"] == '"micro-sims"' and c["sheep-brain"] == '"random"'
    assert (
        c["teacher-rollouts"] == "200"
        and "wolf-sim-length" in c
        and "sheep-sim-length" not in c
    )
    assert 'variable="wolf-sim-num"' in text
    with pytest.raises(ValueError):
        pipeline.experiment_xml(CONFIG, "sample", "cows", Path("/out"))


def test_collect_probability_per_species():
    sets = {
        "sample": {
            **CONFIG["sets"]["sample"],
            "collect_probability": {"sheep": 0.004, "wolves": 0.012},
        }
    }
    config = {**CONFIG, "sets": sets}
    assert (
        constants(pipeline.experiment_xml(config, "sample", "sheep", Path("/o")))[
            "collect-probability"
        ]
        == "0.004"
    )
    assert (
        constants(pipeline.experiment_xml(config, "sample", "wolves", Path("/o")))[
            "collect-probability"
        ]
        == "0.012"
    )
    assert (
        constants(pipeline.experiment_xml(CONFIG, "sample", "wolves", Path("/o")))[
            "collect-probability"
        ]
        == "0.01"
    )


def test_read_rows_parses_and_orders(tmp_path):
    def line(run, tick, who, text):
        fields = [
            f"{run}-{tick}-{who}",
            run,
            tick,
            who,
            "sheep",
            12,
            0.5,
            -1,
            90,
            5,
            -1000,
            3,
            2,
        ]
        fields += [
            "micro-sims",
            3,
            3,
            "random",
            1,
            1,
            "left",
            "/img/x.png",
            text,
            "[1 -1000]",
            "[2.5 3]",
            "[0 0]",
        ]
        return ",".join(
            f'"{f}"' if isinstance(f, str) and ("\n" in f or " " in f) else str(f)
            for f in fields
        )

    (tmp_path / "rows-2.csv").write_text(line(2, 60, 7, "two\nlines") + "\n")
    (tmp_path / "rows-1.csv").write_text(
        line(1, 70, 3, "b") + "\n" + line(1, 60, 9, "a") + "\n"
    )
    rows = pipeline.read_rows(tmp_path)
    assert [(r["run"], r["tick"], r["who"]) for r in rows] == [
        (1, 60, 9),
        (1, 70, 3),
        (2, 60, 7),
    ]
    assert rows[2]["text"] == "two\nlines"
    assert rows[0]["rewards_left"] == [1.0, -1000.0] and rows[0][
        "rewards_straight"
    ] == [2.5, 3.0]
    (tmp_path / "rows-3.csv").write_text("1,2,3\n")
    with pytest.raises(ValueError):
        pipeline.read_rows(tmp_path)


def test_q_values_and_standard_errors():
    rewards = [[1, 3, 5, 7], [2, 2, 2, 2], [0, 0, 4, 4]]
    assert labels.q_values(rewards) == [4, 2, 2]
    assert labels.q_values(rewards, 2) == [2, 2, 0]
    assert labels.q_values(rewards, 2, 2) == [6, 2, 4]
    se = labels.standard_errors(rewards)
    assert se[0] == pytest.approx(math.sqrt(20 / 3) / 2) and se[1] == 0


def test_died_recognises_a_death_in_any_step():
    assert labels.died(-1000, -1000, 3, 0.8) and labels.died(-801, -1000, 3, 0.8)
    assert labels.died(-641.8, -1000, 3, 0.8)  # died in the last of three steps
    assert not labels.died(-2.44, -1000, 3, 0.8) and not labels.died(40, -1000, 3, 0.8)


def test_softmax_and_best():
    p = labels.softmax([0, 0, math.log(2)], 1.0)
    assert p == pytest.approx([0.25, 0.25, 0.5])
    assert labels.softmax([-1000, -999, -999], 0.01) == pytest.approx([0, 0.5, 0.5])
    assert labels.best([1, 3, 3]) == 1 and labels.best([2, 2, 2]) == 0


def test_choose_label():
    rng = random.Random(0)
    assert labels.choose_label([0, 5, 1], "argmax", 1.0, rng) == "straight"
    # equally good actions are drawn, also when their sums differ by rounding
    ties = [
        labels.choose_label([3, 1, 3 + 1e-12], "argmax", 1.0, rng) for _ in range(300)
    ]
    assert set(ties) == {"left", "right"} and 100 < ties.count("left") < 200
    assert {
        labels.choose_label([2, 2, 2], "argmax", 1.0, labels.rng_for(0, f"1-2-{i}"))
        for i in range(50)
    } == set(labels.LABELS)
    draws = [labels.choose_label([0, 0, 0], "sample", 1.0, rng) for _ in range(300)]
    assert set(draws) == set(labels.LABELS)
    assert labels.choose_label([0, 500, 0], "sample", 1.0, rng) == "straight"
    with pytest.raises(ValueError):
        labels.choose_label([0, 0, 0], "vote", 1.0, rng)
    a = labels.choose_label([0, 0, 0], "sample", 1.0, labels.rng_for(0, "1-2-3"))
    assert a == labels.choose_label(
        [0, 0, 0], "sample", 1.0, labels.rng_for(0, "1-2-3")
    )


def test_is_clear_and_split_half_agreement():
    clear = [[10, 10.1, 9.9, 10], [0, 0.1, -0.1, 0], [0, 0.1, -0.1, 0]]
    noisy = [[2, 2, 0, 0], [0, 0, 2, 2], [1, 1, 1, 1]]
    assert labels.is_clear(clear) and not labels.is_clear(noisy)
    every, among_clear, n_clear = labels.split_half_agreement([clear, noisy], 2)
    assert n_clear == 1 and among_clear == 1.0
    assert every == 0.5  # the noisy example's halves name different actions
    with pytest.raises(ValueError):
        labels.split_half_agreement([clear], 3)


def test_mean_regret():
    # the first two rollouts name "left"; the last two say "straight" is better by 3
    misled = [[5, 5, 0, 0], [0, 0, 3, 3], [0, 0, 0, 0]]
    agreed = [[5, 5, 5, 5], [0, 0, 3, 3], [0, 0, 0, 0]]
    assert labels.mean_regret([misled], 2, 2) == 3
    assert labels.mean_regret([misled, agreed], 2, 2) == 1.5
    with pytest.raises(ValueError):
        labels.mean_regret([misled], 3, 2)


def test_reliability_summary_counts_ties_and_deaths():
    rows = [
        {
            "rewards_left": [1.0, 1.0],
            "rewards_straight": [1.0, 1.0],
            "rewards_right": [0.0, 0.0],
        },
        {
            "rewards_left": [-641.8, 0.0],
            "rewards_straight": [5.0, 5.2],
            "rewards_right": [0.0, 0.1],
        },
    ]
    config = {
        "world": {"death_penalty": -1000},
        "teacher": {"length": 3, "discount": 0.8},
    }
    lines = reliability.summarize(rows, [1], config)
    assert "- Examples: 2; with a death in at least one rollout: 1 (50%)." in lines
    assert (
        lines[-1]
        == "- Best action (all rollouts): left 0%, straight 50%, right 0%; exact ties for the best 50%."
    )


DATASET_CONFIG = {
    "world": {"death_penalty": -1000},
    "teacher": {"rollouts": 2, "length": 3, "discount": 0.8},
    "labels": {"rule": "argmax", "tau": 1.0, "seed": 0},
    "prompt": {
        "sheep": "Energy {energy}, gain {gain}.\nWhich way do you go: left, straight or right?",
        "values": {"sheep": {"gain": 5}},
    },
    "text_view": {
        "enabled": False,
        "sheep": {"animal_limit": 2, "facing": "wolves", "grass_radius": 0},
    },
}


def collected_row(example_id, left, straight, right, species="sheep"):
    return {
        "id": example_id, "species": species, "picture": f"/img/{example_id}.png", "text": "t", "run": 1, "tick": 60,
        "energy": "12", "heading": "0", "vision": "5", "sheep_sim_num": "3", "wolf_sim_num": "1", "behaviour_label": "left",
        "rewards_left": left, "rewards_straight": straight, "rewards_right": right,
    }  # fmt: skip


def test_contested_grass():
    from tools.microsims import contest

    # moves end on (-1, 1), (0, 1) and (1, 1); a sheep on the right that faces left can reach (1, 1)
    view = {"offset": [-0.1, 0.4], "sheep": [[2, 1, 270]], "grass": [[-1, 1], [1, 1]]}
    assert contest.ends(-0.1, 0.4, 0) == [(-1, 1), (0, 1), (0, 1)]
    view["offset"] = [0.2, 0.3]
    moves, patches = contest.rivals(view, 0)
    assert patches == [(0, 1), (0, 1), (1, 1)]
    assert [green for green, _ in moves] == [False, False, True]
    assert moves[2][1] == pytest.approx(1 / 3)
    assert not contest.is_contested(view, 0, 0.3)  # only one patch with grass
    view["grass"] = [[0, 1], [1, 1]]
    assert contest.is_contested(view, 0, 0.3)
    assert not contest.is_contested(view, 0, 0.4)
    assert not contest.is_contested(view | {"sheep": []}, 0, 0.3)


def test_contested_states_are_added_under_their_own_ids(tmp_path, monkeypatch):
    view = {"offset": [0.2, 0.3], "wolves": [], "bare": []}
    hot = view | {"sheep": [[2, 1, 270]], "grass": [[0, 1], [1, 1]]}
    rows = [
        {"id": "1-60-7", "run": 1, "heading": "0", "view": hot},
        {"id": "1-60-8", "run": 1, "heading": "0", "view": hot | {"sheep": []}},
    ]
    read = []
    monkeypatch.setattr(pipeline, "read_rows", lambda p: read.append(p) or rows)
    source = {"contested": {"sheep": {"states": "worlds", "gap": 0.3}}}
    added = dataset.contested_rows(tmp_path, source, "sheep")
    assert [(r["id"], r["run"]) for r in added] == [("play-1-60-7", "play-1")]
    assert read == [tmp_path / "worlds"] and rows[0]["id"] == "1-60-7"
    assert dataset.contested_rows(tmp_path, source, "wolves") == []
    assert dataset.contested_rows(tmp_path, {}, "sheep") == []


def test_dataset_record():
    r = dataset.record(
        collected_row(
            "1-60-7", [1.0, 3.0, 99.0], [2.0, 2.0, 99.0], [-641.8, 0.0, 99.0]
        ),
        DATASET_CONFIG,
    )
    assert r["q"] == [2.0, 2.0, -320.9]  # only the first two rollouts count
    assert r["best"] == ["left", "straight"] and r["label"] == "left" and r["death"]
    assert r["target"] == pytest.approx([0.5, 0.5, 0.0]) and not r["clear"]
    assert r["behaviour_rollouts"] == 3 and r["energy"] == 12.0
    clear = dataset.record(
        collected_row("1-60-8", [0.0, 0.0], [3.0, 3.0], [0.0, 0.0]), DATASET_CONFIG
    )
    assert clear["clear"] and clear["best"] == ["straight"] and not clear["death"]
    with pytest.raises(ValueError):
        dataset.record(collected_row("1-60-9", [0.0], [0.0], [0.0]), DATASET_CONFIG)


def test_dataset_draw_is_reproducible_and_keeps_order():
    rows = list(range(100))
    a = dataset.draw(rows, 10, 0, "train/sheep")
    assert (
        a == dataset.draw(rows, 10, 0, "train/sheep")
        and a == sorted(a)
        and len(set(a)) == 10
    )
    assert a != dataset.draw(rows, 10, 0, "val/sheep")
    assert dataset.draw(rows, None, 0, "x") == rows
    thinned = dataset.draw(rows, 20, 0, "train/wolves", 0.25, lambda r: r % 2 == 0)
    assert (
        len(thinned) == 20
        and sum(r % 2 == 0 for r in thinned) == 5
        and thinned == sorted(thinned)
    )
    with pytest.raises(ValueError):
        dataset.draw(
            rows, 80, 0, "x", 0.1, lambda r: r % 2 == 0
        )  # 72 others wanted, 50 there
    with pytest.raises(ValueError):
        dataset.draw(rows, 101, 0, "x")


def test_dataset_stats_and_report():
    records = [
        dataset.record(
            collected_row("1-60-1", [1.0, 3.0], [2.0, 2.0], [-641.8, 0.0]),
            DATASET_CONFIG,
        ),
        dataset.record(
            collected_row("1-60-2", [0.0, 0.0], [3.0, 3.0], [0.0, 0.0]), DATASET_CONFIG
        ),
    ]
    s = dataset.stats(records)
    assert (
        s["examples"] == 2
        and s["episodes"] == 1
        and s["ties"] == 0.5
        and s["clear"] == 0.5
        and s["death"] == 0.5
    )
    assert s["three_way_ties"] == 0.0
    assert s["labels"] == {"left": 0.5, "straight": 0.5, "right": 0.0}
    assert s["best"] == {"left": 0.0, "straight": 0.5, "right": 0.0}
    assert s["label_is_best"] == 1.0 and s["label_is_best_clear"] == 1.0
    assert s["behaviour_rollouts"] == {3: 2}
    lines = dataset.report_lines({("sheep", "train"): s}, {("sheep", "train"): 7})
    assert lines[2].startswith("| sheep | train | 2 (7) | 1 | 50% / 50% / 0% |")
    assert "| 50.0% (0.0%) |" in lines[2]
    tie = collected_row("1-60-3", [1.0, 1.0], [1.0, 1.0], [1.0, 1.0])
    no_tie = collected_row("1-60-4", [1.0, 1.0], [1.0, 1.0], [0.0, 1.0])
    assert dataset.is_three_way_tie(
        tie, DATASET_CONFIG
    ) and not dataset.is_three_way_tie(no_tie, DATASET_CONFIG)


def metric_record(q, target, label, best, clear=True, death=False):
    return {
        "q": q,
        "target": target,
        "label": label,
        "best": best,
        "clear": clear,
        "death": death,
    }


def test_offline_metrics_summary():
    from tools.microsims import offline_metrics

    records = [
        metric_record([0.0, 5.0, 1.0], [0.0, 1.0, 0.0], "straight", ["straight"]),
        metric_record(
            [-500.0, 2.0, 2.0],
            [0.0, 0.5, 0.5],
            "right",
            ["straight", "right"],
            clear=False,
            death=True,
        ),
        metric_record(
            [1.0, 1.0, 1.0],
            [1 / 3, 1 / 3, 1 / 3],
            "left",
            ["left", "straight", "right"],
            clear=False,
        ),
    ]
    probabilities = [[0.1, 0.8, 0.1], [0.7, 0.2, 0.1], [0.2, 0.3, 0.5]]
    s = offline_metrics.summarize(records, probabilities)
    assert (
        s["examples"] == 3
        and s["decided"] == 2
        and s["clear"] == 1
        and s["danger"] == 1
    )
    assert (
        s["agreement"] == 0.5
        and s["agreement_clear"] == 1.0
        and s["agreement_danger"] == 0.0
    )
    assert s["regret"] == pytest.approx(502 / 3) and s["regret_danger"] == 502
    assert s["regret_worst"] == pytest.approx((5 + 502 + 0) / 3)
    assert s["regret_random"] == pytest.approx((3 + (2 + 496 / 3) + 0) / 3)
    assert s["loss_labels"] == pytest.approx(
        -(math.log(0.8) + math.log(0.1) + math.log(0.2)) / 3
    )
    assert s["loss_floor"] == pytest.approx((0 + math.log(2) + math.log(3)) / 3)
    assert s["picks"] == {"left": 1 / 3, "straight": 1 / 3, "right": 1 / 3}
    assert offline_metrics.cross_entropy(
        [0.0, 1.0, 0.0], [0.5, 0.0, 0.5]
    ) == pytest.approx(-math.log(1e-12))
    assert "| 50.0% of 2 |" in offline_metrics.markdown([("m", s)])[2]
    with pytest.raises(ValueError):
        offline_metrics.summarize(records, probabilities[:2])


def test_plain_template_renders_the_extensions_prompt():
    jinja2 = pytest.importorskip("jinja2")  # in decision-train, not in decision-tools
    from tools.microsims import training_files

    record = {"id": "1-2-3", "label": "left", "picture": "/p.png", "text": "T"}
    template = jinja2.Template(training_files.PLAIN_TEMPLATE)
    vision = "<|vision_start|><|image_pad|><|vision_end|>"
    for picture, prompt in ((False, "T\nAnswer:"), (True, vision + "T\nAnswer:")):
        messages = training_files.training_row(record, picture)["messages"]
        assert template.render(messages=messages[:1]) == prompt
        assert template.render(messages=messages) == prompt + " left"


def test_training_row_and_command(tmp_path):
    from tools.microsims import train, training_files

    record = {"id": "1-2-3", "label": "left", "picture": "/p.png", "text": "T"}
    row = training_files.training_row(record)
    text = {"type": "text", "text": "T"}
    assert "images" not in row and row["messages"][0]["content"] == [text]
    assert row["messages"][1] == {"role": "assistant", "content": " left"}
    row = training_files.training_row(record, picture=True)
    assert row["images"] == ["/p.png"]
    assert row["messages"][0]["content"] == [{"type": "image"}, text]
    data = tmp_path / "training" / "sheep"
    data.mkdir(parents=True)
    (data / "train.jsonl").write_text("{}\n" * 10)
    config = {
        "data_dir": str(tmp_path),
        "training": {"python": "py", "epochs": 2, "batch_size": 4, "lora_rank": 8, "lora_alpha": 16,
                     "learning_rate": 1e-4, "bias_correction": True, "seed": 0, "steps_per_eval": 250},
    }  # fmt: skip
    cmd = train.train_command(config, "sheep", tmp_path / "out")
    assert (
        cmd[:3] == ["py", "-m", "mlx_vlm.train"]
        and cmd[cmd.index("--iters") + 1] == "5"
    )
    assert "--bias-correction" in cmd
    config["training"]["bias_correction"] = False
    assert "--no-bias-correction" in train.train_command(config, "sheep", tmp_path)
    # a repeat with another seed, which run.json then records too; seed 0 is a seed
    seed_of = lambda c: (cmd := train.train_command(c, "sheep", tmp_path))[cmd.index("--seed") + 1]  # fmt: skip
    before = config["training"]["seed"]
    assert seed_of(train.with_seed(config, 7)) == "7"
    assert train.with_seed(config, 0)["training"]["seed"] == 0
    assert train.with_seed(config, None) is config
    assert config["training"]["seed"] == before
    assert "--lr-schedule" not in cmd
    config["training"] |= {"lr_schedule": "constant", "min_learning_rate": 0}
    assert "--lr-schedule" not in train.train_command(config, "sheep", tmp_path)
    config["training"]["lr_schedule"] = "cosine_decay"
    decay = train.train_command(config, "sheep", tmp_path)
    i = decay.index("--lr-schedule")
    assert decay[i + 1 : i + 4] == ["cosine_decay", "--min-learning-rate", "0"]
    assert "--train-on-completions" in cmd and cmd[cmd.index("--model") + 1] == str(
        tmp_path / "base-plain"
    )
    assert (
        train.train_command(config, "sheep", tmp_path / "out", 40)[
            cmd.index("--iters") + 1
        ]
        == "40"
    )


def test_dangerous_states_are_repeated_in_the_training_file_only(tmp_path):
    from tools.microsims import training_files

    def entry(name, shares):
        return {"id": name, "label": "left", "text": f"T {name}", "death_share": shares}

    states = [entry("calm", [0.3, 0.3, 0.34]), entry("wolf", [0.0, 0.05, 0.0]), entry("near", [0.9, 0.1, 0.0])]  # fmt: skip
    ids = lambda rows: [r["id"] for r in rows]
    # every state once, then the dangerous ones again
    assert ids(training_files.repeat_danger(states, 2, 0.05)) == ["calm", "wolf", "near", "wolf", "near"]  # fmt: skip
    assert ids(training_files.repeat_danger(states, 1, 0.05)) == ids(states)
    config = {
        "data_dir": str(tmp_path),
        "snapshot": {"send": False},
        "training": {"validation_examples": 200, "danger_repeat": {"sheep": 2, "wolves": 1}, "danger_spread": 0.05},
    }  # fmt: skip
    for species in ("sheep", "wolves"):
        folder = tmp_path / "datasets" / species
        folder.mkdir(parents=True)
        for name in ("train", "val"):
            (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in states))  # fmt: skip
    assert training_files.write_training_files(config, "sheep")[1:] == (5, 3)
    assert training_files.write_training_files(config, "wolves")[1:] == (3, 3)


def test_training_files_of_another_template_are_refused(tmp_path):
    from tools.microsims import training_files

    file = tmp_path / "train.jsonl"
    row = '{"messages": [{"content": []}, {"content": "%s"}]}\n'
    file.write_text(row % " left" + row % " right")
    training_files.check_training_rows(file)
    with pytest.raises(SystemExit):  # the config sends pictures, the file has none
        training_files.check_training_rows(file, picture=True)
    file.write_text(row % " left" + row % "Answer: right")
    with pytest.raises(SystemExit):
        training_files.check_training_rows(file)


def test_plain_base_follows_the_template_and_the_base_model(tmp_path):
    import json

    from tools.microsims import training_files

    for name, extra in (("a", "only-a.json"), ("b", "only-b.json")):
        source = tmp_path / name
        source.mkdir()
        (source / "tokenizer_config.json").write_text(json.dumps({"from": name}))
        (source / "chat_template.jinja").write_text("original")
        (source / "weights").write_text(name)
        (source / extra).write_text("")
    config = {
        "data_dir": str(tmp_path / "data"),
        "training": {"base_model": str(tmp_path / "a")},
    }
    base = training_files.ensure_plain_base(config)
    assert (base / "weights").read_text() == "a"
    (base / "chat_template.jinja").write_text("an older template")
    config["training"]["base_model"] = str(tmp_path / "b")
    assert training_files.ensure_plain_base(config) == base
    assert (base / "chat_template.jinja").read_text() == training_files.PLAIN_TEMPLATE
    assert json.loads((base / "tokenizer_config.json").read_text()) == {
        "from": "b",
        "chat_template": training_files.PLAIN_TEMPLATE,
    }
    assert (base / "weights").read_text() == "b"
    assert (base / "only-b.json").exists() and not (base / "only-a.json").is_symlink()
    # the model's own files are not touched
    assert (tmp_path / "a" / "weights").read_text() == "a"
    assert (tmp_path / "b" / "chat_template.jinja").read_text() == "original"


def test_sheep_baselines_read_the_text_view():
    from tools.microsims import baselines, offline_metrics, textview

    # a wolf 2 patches to the right that faces the sheep; grass only where "right" ends
    view = {"offset": [0, 0], "wolves": [[2, 0, 270]], "sheep": [[0, 3, 0]], "grass": [[1, 1]],
            "bare": [[0, 0], [0, 1], [-1, 1]]}  # fmt: skip
    settings = {"animal_limit": 6, "facing": "wolves", "grass_radius": 3}
    text = textview.insert(
        f"Rules.\n{textview.QUESTION}", textview.render(view, 0, "sheep", settings)
    )
    grass, wolves = baselines.read_sheep_view(text)
    assert grass == [False, False, True]
    assert wolves == [pytest.approx((0.0, 2.0, -90.0))]
    rules = baselines.RULES
    assert rules["grass, then far from wolves"](text) == [0, 0, 1]
    assert rules["far from wolves, then grass"](text) == [1, 0, 0]
    # without wolves only the grass counts, and equal moves share the choice
    calm = textview.render(view | {"wolves": [], "grass": []}, 0, "sheep", settings)
    calm = textview.insert(f"Rules.\n{textview.QUESTION}", calm)
    assert rules["far from wolves, then grass"](calm) == pytest.approx([1 / 3] * 3)

    record = metric_record([3.0, 0.0, 0.0], [1, 0, 0], "left", ["left"]) | {
        "text": text
    }
    rows = dict(baselines.summaries([record]))
    assert rows["random"]["agreement"] == pytest.approx(1 / 3)
    assert rows["random"]["regret"] == pytest.approx(2.0)
    assert rows["random"]["picks"] == pytest.approx(
        {"left": 1 / 3, "straight": 1 / 3, "right": 1 / 3}
    )
    assert rows["far from wolves, then grass"]["regret"] == 0
    assert offline_metrics.choices([0.4, 0.4, 0.2]) == [0, 1]


def test_parse_view_reads_the_nested_netlogo_lists():
    text = "[[0.25 -0.1] [[2 -1 90] [0 3 12.5]] [] [[0 0] [1 0]] [[-1 2]]]"
    view = pipeline.parse_view(text)
    assert view == {
        "offset": [0.25, -0.1],
        "wolves": [[2, -1, 90], [0, 3, 12.5]],
        "sheep": [],
        "grass": [[0, 0], [1, 0]],
        "bare": [[-1, 2]],
    }
    assert pipeline.parse_view("") is None


def test_read_rows_accepts_rows_without_the_view_column(tmp_path):
    old = [
        "1-5-7",
        "1",
        "5",
        "7",
        "sheep",
        "4",
        "0",
        "0",
        "90",
        *["x"] * 13,
        "[1 2]",
        "[3]",
        "[4]",
    ]
    assert len(old) == len(pipeline.COLUMNS) - 1
    new = [*old[:-3], "[1]", "[2]", "[3]", "[[0 0] [] [] [[0 0]] []]"]
    new[0], new[2] = "1-6-7", "6"
    with open(tmp_path / "rows-1.csv", "w", newline="") as f:
        import csv

        csv.writer(f).writerows([old, new])
    rows = pipeline.read_rows(tmp_path)
    assert rows[0]["view"] is None
    assert rows[1]["view"]["grass"] == [[0, 0]]
    assert rows[0]["rewards_left"] == [1.0, 2.0]


def test_textview_positions_and_landings():
    from tools.microsims import textview

    # facing east: a point to the east is ahead, one to the south is to the right
    assert textview.position(2, 0, 90) == (20, 0)
    assert textview.position(0, -1, 90) == (0, 10)
    assert textview.position(0, 1, 90) == (0, -10)
    assert textview.position(-1, 0, 90) == (-10, 0)
    assert textview.position(1, 1, 0) == (10, 10)
    assert textview.position(0, 0, 123) == (0, 0)
    assert textview.patch_of(0.5, -0.5) == (1, 0) and textview.patch_of(
        0.49, -0.51
    ) == (0, -1)
    view = {
        "offset": [0.0, 0.0],
        "wolves": [[1, 1, 180]],
        "sheep": [[0, 1, 0], [0.2, 0.8, 90]],
        "grass": [[0, 1], [0, 0]],
        "bare": [[1, 1], [-1, 1]],
    }
    spots = textview.landings(
        view, 0
    )  # left ends at (-0.5, 0.87), right at (0.5, 0.87)
    assert spots["left"] == {"ground": "grass", "wolves": 0, "sheep": 2}
    assert spots["straight"] == {"ground": "grass", "wolves": 0, "sheep": 2}
    assert spots["right"] == {"ground": "bare", "wolves": 1, "sheep": 0}


def test_textview_render():
    from tools.microsims import textview

    view = {
        "offset": [0.0, 0.0],
        "wolves": [[0, -2, 90]],
        "sheep": [],
        "grass": [[0, 1], [3, 3]],
        "bare": [[1, 1], [-1, 1], [0, 0]],
    }
    settings = {"animal_limit": 6, "facing": "wolves", "grass_radius": 3}
    text = textview.render(view, 0, "sheep", settings)
    assert text.splitlines() == [
        "Where each move lands you:",
        "left: grass",
        "straight: grass",
        "right: bare ground",
        "Wolves (ahead, right, facing): -2.0, 0.0, 90",
        "Other sheep (ahead, right): none",
        "Grass (ahead, right): 1.0, 0.0",
    ]
    several = view | {"sheep": [[3, 0, 0], [-1, 0, 0]], "wolves": []}
    assert textview.render(several, 0, "sheep", settings).splitlines()[4:6] == [
        "Wolves (ahead, right, facing): none",
        "Other sheep (ahead, right): 0.0, -1.0; 0.0, 3.0",
    ]
    settings |= {"facing": "both", "grass_radius": 0}
    assert textview.render(view, 0, "wolves", settings).splitlines()[4:] == [
        "Sheep (ahead, right, facing): none",
        "Other wolves (ahead, right, facing): -2.0, 0.0, 90",
    ]
    assert (
        textview.insert(f"Rules.\n{textview.QUESTION}", "VIEW")
        == f"Rules.\nVIEW\n{textview.QUESTION}"
    )
    with pytest.raises(ValueError):
        textview.insert("Rules.", "VIEW")


def test_dataset_record_builds_the_prompt():
    row = collected_row("1-60-9", [0.0, 0.0], [3.0, 3.0], [0.0, 0.0])
    row["view"] = {"offset": [0, 0], "wolves": [], "sheep": [], "grass": [[0, 1]], "bare": []}  # fmt: skip
    question = "Which way do you go: left, straight or right?"
    # built from the config's template, not from the text that was collected ("t")
    assert (
        dataset.record(row, DATASET_CONFIG)["text"] == f"Energy 12, gain 5.\n{question}"
    )
    view = DATASET_CONFIG["text_view"] | {"enabled": True}
    r = dataset.record(row, DATASET_CONFIG | {"text_view": view})
    assert r["text"].splitlines() == [
        "Energy 12, gain 5.",
        "Where each move lands you:",
        "left: grass",  # ends at x = -0.5, which NetLogo rounds up to patch 0
        "straight: grass",
        "right: unknown ground",
        "Wolves (ahead, right, facing): none",
        "Other sheep (ahead, right): none",
        question,
    ]
    with pytest.raises(ValueError, match="view column"):
        dataset.record(row | {"view": None}, DATASET_CONFIG | {"text_view": view})
    unknown = DATASET_CONFIG["prompt"] | {"sheep": "{energi}"}
    with pytest.raises(ValueError, match="energi"):
        dataset.record(row, DATASET_CONFIG | {"prompt": unknown})


def test_textview_rounding_and_directions():
    from tools.microsims import textview

    # halves go up, also below zero
    assert [textview.half_up(v, 10) for v in (0.25, 0.349, -0.25, 2.0)] == [
        3,
        3,
        -2,
        20,
    ]
    assert [textview.one_decimal(t) for t in (0, 3, 20, 125, -3, -21)] == [
        "0.0", "0.3", "2.0", "12.5", "-0.3", "-2.1",
    ]  # fmt: skip
    # a hair to the left of straight ahead is not "-0.0"
    assert textview.position(-0.01, 1, 0) == (10, 0)
    # one direction is written one way: straight back is 180, never -180
    assert [textview.direction(d) for d in (0, 180, -180, 179.5, -179.5, 540, 180.4, -90.5)] == [
        0, 180, 180, 180, -179, 180, 180, -90,
    ]  # fmt: skip
    view = {"offset": [0, 0], "wolves": [[0, -2, 180], [0, 2, -180]], "sheep": [], "grass": [], "bare": []}  # fmt: skip
    assert [f for _, _, f in textview.animals(view, "wolves", 0, 6)] == [180, 180]
    # the nearest come first and the list is cut at the limit
    many = {"offset": [0, 0], "wolves": [[0, d, 0] for d in (3, 1, 2)], "sheep": [], "grass": [], "bare": []}  # fmt: skip
    assert [a for a, *_ in textview.animals(many, "wolves", 0, 2)] == [10, 20]
    # equally far as written: from left to right, whatever the computed distances are
    grass = {"offset": [0, 0], "grass": [[1, 0], [0, 1], [-1, 0], [0, -1.02]]}
    assert textview.grass_patches(grass, 0, 2) == [(0, -10), (-10, 0), (10, 0), (0, 10)]  # fmt: skip


def test_runs_refuse_to_overwrite_and_record_the_prompt(tmp_path):
    from tools.microsims import runs

    config = {
        "prompt": {"sheep": "S", "wolf": "W"},
        "snapshot": {"orientation": "north-up"},
        "world": {"vision": 5},
        "text_view": {"enabled": True},
        "labels": {"rule": "sample"},
        "teacher": {"rollouts": 400},
        "training": {"batch_size": 2},
    }
    training = tmp_path / "training"
    training.mkdir()
    (training / "train.jsonl").write_text("a\nb\n")
    (training / "valid.jsonl").write_text("c\n")
    run = tmp_path / "models" / "sheep-a"
    run.mkdir(parents=True)
    runs.check_new_run_folder(run)  # an empty folder is fine
    record = runs.run_record(config, "sheep", training, "cmd")
    assert record["files"]["train.jsonl"]["rows"] == 2 and record["command"] == "cmd"
    assert len(record["files"]["valid.jsonl"]["sha256"]) == 64
    runs.write_run_record(run, record)
    with pytest.raises(SystemExit):
        runs.check_new_run_folder(run)

    assert runs.prompt_mismatch(run, config) is None
    changed = config | {"text_view": {"enabled": False}}
    assert "text_view" in runs.prompt_mismatch(run, changed)
    other = config | {"prompt": {"sheep": "S", "wolf": "a new wolf prompt"}}
    assert runs.prompt_mismatch(run, other) is None  # a sheep model does not read it
    own = config | {"prompt": {"sheep": "new", "wolf": "W"}}
    assert "(prompt)" in runs.prompt_mismatch(run, own)
    assert "missing" in runs.prompt_mismatch(tmp_path / "models" / "old", config)

    (run / "0001000_weights.safetensors").write_text("")
    step = runs.adapter_file(run, 1000)
    assert step.name == "0001000_weights.safetensors" and runs.adapter_file(run) == run
    with pytest.raises(SystemExit):
        runs.adapter_file(run, 1500)
    assert (
        runs.prompt_mismatch(step, config) is None
    )  # a weights file: its folder's record
    assert runs.evaluation_name(None) == "base"
    assert runs.evaluation_name(run) == "sheep-a"
    assert runs.evaluation_name(run, 1000) == "sheep-a-step1000"

    stem = tmp_path / "evaluation" / "sheep-a-sheep-val"
    stem.parent.mkdir()
    runs.check_new_output(stem, overwrite=False)
    (tmp_path / "evaluation" / "sheep-a-sheep-val.json").write_text("{}")
    with pytest.raises(SystemExit):
        runs.check_new_output(stem, overwrite=False)
    runs.check_new_output(stem, overwrite=True)
