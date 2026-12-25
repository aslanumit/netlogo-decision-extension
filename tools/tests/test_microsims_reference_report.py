"""Tests for tools/microsims/reference_report.py on a small hand-made BehaviorSpace table."""

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.microsims import reference_report as rr

COLUMNS = [
    "[run number]", "sheep-sim-num", "sheep-sim-length", "wolf-sim-num", "wolf-sim-length", "[step]",
    rr.SEED_COLUMN, "count sheep", "count wolves", "grass",
    "sheep-efficiency-weighted-sum", "total-sheep-actions",
    "wolf-efficiency-weighted-sum", "sheep-escape-efficiency-weighted-sum", "total-wolf-actions",
]  # fmt: skip


def table(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def run_rows(run, seed, rollouts, sheep_late, eff_sum, actions, last_step=1000):
    """Three rows of one run: tick 0, tick 500 and the last tick."""
    return [
        [run, rollouts, 3, 1, 1, 0, seed, 50, 50, 900, 0.0, 0, 0.0, 0.0, 0],
        [
            run,
            rollouts,
            3,
            1,
            1,
            500,
            seed,
            sheep_late,
            60,
            900,
            eff_sum / 2,
            actions // 2,
            5.0,
            40.0,
            50,
        ],
        [
            run,
            rollouts,
            3,
            1,
            1,
            last_step,
            seed,
            sheep_late + 20,
            80,
            900,
            eff_sum,
            actions,
            10.0,
            90.0,
            100,
        ],
    ]


def test_read_table_skips_the_preamble():
    text = (
        "\n".join(
            ["preamble"] * rr.TABLE_HEADER_LINES
            + ['"[run number]","[step]"', '"1","0"']
        )
        + "\n"
    )
    t = rr.read_table(io.StringIO(text))
    assert list(t.columns) == ["[run number]", "[step]"]
    assert len(t) == 1


def test_per_run_uses_final_sums_and_late_population():
    t = table(run_rows(1, 0, 20, 200, 400.0, 200) + run_rows(2, 1, 20, 100, 100.0, 100))
    runs = rr.per_run(t, "sheep").set_index("run")
    assert runs.loc[1, "sheep_efficiency"] == pytest.approx(2.0)
    assert runs.loc[2, "sheep_efficiency"] == pytest.approx(1.0)
    assert runs.loc[1, "wolf_efficiency"] == pytest.approx(0.1)
    assert runs.loc[1, "escape_efficiency"] == pytest.approx(0.9)
    # ticks 500 and 1000 count, tick 0 does not
    assert runs.loc[1, "sheep_population"] == pytest.approx(210.0)
    assert runs.loc[1, "rollouts"] == 20
    assert runs.loc[2, "seed"] == 1


def test_per_run_drops_unfinished_runs():
    rows = run_rows(1, 0, 20, 200, 400.0, 200) + run_rows(2, 1, 20, 100, 100.0, 100)[:2]
    runs = rr.per_run(table(rows), "sheep")
    assert list(runs["run"]) == [1]


def test_interval_is_the_t_interval():
    mean, half = rr.interval(pd.Series([1.0, 2.0, 3.0]))
    assert mean == pytest.approx(2.0)
    assert half == pytest.approx(4.302652729911275 * 1.0 / 3**0.5)
    assert rr.interval(pd.Series([5.0]))[0] == 5.0


def test_per_setting_and_markdown():
    t = table(
        run_rows(1, 0, 20, 200, 400.0, 200)
        + run_rows(2, 1, 20, 100, 100.0, 100)
        + run_rows(3, 0, 1, 50, 90.0, 100)
    )
    summary = rr.per_setting(rr.per_run(t, "sheep"), ["sheep_efficiency"])
    assert list(summary["rollouts"]) == [1, 20]
    assert summary.loc[1, "n"] == 2
    assert summary.loc[1, "sheep_efficiency"] == pytest.approx(1.5)
    md = rr.markdown_table(summary, ["sheep_efficiency"], {"sheep_efficiency": 3})
    assert md.splitlines()[0] == "| rollouts | length | n | sheep_efficiency |"
    assert "| 20 | 3 | 2 | 1.500 ± " in md
