"""Checks on the shipped demo files that headless runs don't cover."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_demos_name_only_models_of_the_extensions_list():
    """The recommended models are in ModelHub.CURATED; other names may not be on the Hub at all."""
    hub = (ROOT / "src/main/java/decision/ModelHub.java").read_text()
    curated = hub[hub.index("CURATED =") : hub.index("public record Listing")]
    known = re.findall(r'"([\w.-]+/[\w.-]+)",\s*"(\w+)"', curated)
    names = {f"{repo}:{tag}" for repo, tag in known}
    assert len(names) == curated.count("new Curated(")
    texts = [*ROOT.glob("demo/**/*.nlogox"), ROOT / "README.md"]
    for path in texts:
        used = re.findall(r"[\w-]+/[\w.-]+-(?:GGUF|gguf):\w+", path.read_text())
        assert set(used) <= names, path.name


def test_no_compiled_python_tracked():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert [f for f in tracked if f.endswith(".pyc") or "__pycache__" in f] == []
