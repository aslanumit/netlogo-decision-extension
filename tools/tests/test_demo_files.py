"""Checks on the shipped demo files that headless runs don't cover."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def info_text(model: str) -> str:
    s = (ROOT / "demo" / model).read_text()
    return re.search(r"<info><!\[CDATA\[(.*?)\]\]></info>", s, re.DOTALL).group(1)


def test_sugarscape_info_starts_with_decision_model_section():
    info = info_text("Sugarscape Decision.nlogox").lstrip()
    assert info.startswith("## DECISION-MODEL VERSION")
    for needed in [
        "umitaslan/Qwen3.5-0.8B-Sugarscape-GGUF:BF16",
        "Sugarscape agent. sugar 24, metabolism 4, vision 6.",
        "same snapshot",
        "`.gguf` path",
        "this modified version is under the same license",
    ]:
        assert needed in info, needed


def test_no_compiled_python_tracked():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert [f for f in tracked if f.endswith(".pyc") or "__pycache__" in f] == []
