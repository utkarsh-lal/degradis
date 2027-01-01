"""`degradis run`, `degradis submit` and `degradis recheck`: run a model on the benchmark and enter it on the leaderboard.

What an entry needs is defined in one place, leaderboard/build_leaderboard.py; this package only asks it.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CORPORA = ROOT / "data_cache" / "corpora"
RUNS = ROOT / "data_cache" / "submissions"


def board():
    """The leaderboard's own check (leaderboard/build_leaderboard.py) as a module."""
    name = "build_leaderboard"
    if name not in sys.modules:
        path = ROOT / "leaderboard" / f"{name}.py"
        if not path.is_file():
            raise SystemExit("the leaderboard files are missing: use a copy of the Degradis repository (git clone), "
                             "installed with  python -m pip install -e .")
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules[name]


def run_folder(model: str, trial: bool = False) -> Path:
    return RUNS / (re.sub(r"[^A-Za-z0-9.#-]+", "__", model) + ("--try" if trial else ""))


def read_rows(folder: Path) -> dict:
    """(subset, condition) -> the result row."""
    path = folder / "results.jsonl"
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as fh:
        return {(r["subset"], r["condition"]): r for r in map(json.loads, fh)}


def condition(label: str):
    from docrobust.retrieval.matrices import CLEAN, Condition

    name, _, level = label.partition(":")
    return CLEAN if name == "clean" else Condition(name, int(level))
