"""Puts tools/ on sys.path so the tests can import the dev-time scripts as modules."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
