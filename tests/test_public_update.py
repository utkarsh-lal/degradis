"""Tests for docs/release/public_update.py --hold: published files kept at their published version."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _tool():
    path = Path(__file__).resolve().parents[1] / "docs" / "release" / "public_update.py"
    spec = importlib.util.spec_from_file_location("docrobust_release_public_update", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HAVE = {"README.md": ("100644", "a1"), "paper.tex": ("100644", "p1"), "same.txt": ("100644", "s1")}
WANT = {"README.md": ("100644", "a2"), "paper.tex": ("100644", "p2"), "same.txt": ("100644", "s1"),
        "new.py": ("100644", "n1")}


def test_hold_keeps_the_published_version_and_nothing_else():
    want, notes = _tool().apply_hold(WANT, HAVE, ["paper.tex"])
    assert want["paper.tex"] == HAVE["paper.tex"]          # held: the published blob stays
    assert want["README.md"] == WANT["README.md"]          # not held: the private version goes out
    assert want["new.py"] == WANT["new.py"]
    assert notes == ["held at the published version: paper.tex"]
    changed = sorted(p for p in want if p in HAVE and HAVE[p][1] != want[p][1])
    assert changed == ["README.md"]                        # so the held file is neither copied nor committed


def test_hold_of_an_unchanged_file_is_noted():
    _, notes = _tool().apply_hold(WANT, HAVE, ["same.txt"])
    assert notes == ["held, already equal: same.txt"]


def test_hold_refuses_files_that_are_not_public_or_not_staged():
    tool = _tool()
    with pytest.raises(ValueError, match="not in the public repository"):
        tool.apply_hold(WANT, HAVE, ["new.py"])
    with pytest.raises(ValueError, match="not in the staged build"):
        tool.apply_hold({k: v for k, v in WANT.items() if k != "paper.tex"}, HAVE, ["paper.tex"])


def test_no_hold_changes_nothing():
    want, notes = _tool().apply_hold(WANT, HAVE, [])
    assert want == WANT and notes == []
