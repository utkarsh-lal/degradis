"""The shipped data files of the real-capture check (realcapture/): integrity, counts, links, scanner checks, words,
the 12 reference systems, verify-reference and self-test. CPU only, no network."""
from __future__ import annotations

import importlib.util
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

import docrobust.corruptions  # noqa: F401  -- import-order guard: the augraphy/cv2 stack before torch (Windows)
from docrobust.realcapture import CONDITIONS, PROTOCOL
from docrobust.realcapture.artifacts import Track, compute_data_version, read_jsonl, runner_hash, sha256_bytes

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "realcapture"
COUNTS = {"C1": {"pool": 1355, "eligible": 621, "captures": 3105, "queries": 718},
          "C2": {"pool": 446, "eligible": 441, "captures": 441, "queries": 648}}
pytestmark = pytest.mark.skipif(not (DATA / "manifest.json").is_file(), reason="no realcapture/ data folder")


@pytest.fixture(scope="module")
def track():
    return Track(DATA, load_scores=True)


def test_manifest_hashes_data_version_and_runner(track):
    man = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    on_disk = sorted(p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.suffix in (".json", ".jsonl"))
    assert sorted(man["files"]) == [p for p in on_disk if p != "manifest.json"] and len(man["files"]) == 15
    for rel, rec in man["files"].items():
        data = (DATA / rel).read_bytes()
        assert sha256_bytes(data) == rec["sha256"] and len(data) == rec["bytes"], rel
        assert rec["license"].startswith("OmniDocBench terms") if rel.startswith("c1/") else "CC-BY-4.0" in rec["license"]
    assert compute_data_version(DATA) == man["data_version"] in man["accepted_data_versions"]
    assert runner_hash() in man["accepted_runner_hashes"], "a code change needs its runner hash added on purpose"
    assert man["protocol"] == PROTOCOL and len(man["corpus_files"]) == 11


def test_counts_and_links(track):
    pins = json.loads((DATA / "pins.json").read_text(encoding="utf-8"))
    for name, comp in track.components.items():
        n = {"pool": len(comp.pages), "eligible": sum(p["eligible"] for p in comp.pages),
             "captures": len(comp.captures), "queries": len(comp.queries)}
        assert n == COUNTS[name] == pins["counts"][name]
        qids = [q["qid"] for q in comp.queries]
        assert len(set(qids)) == len(qids)
        for q in comp.queries:
            page = comp.page(q["gold_page"])
            assert page["eligible"] and comp.captures_of(q["gold_page"])
            assert set(q["sets"]) <= {"primary", "alt_judge"} and q["sets"]
        for row, rows in comp.scores().items():
            assert [r["gold"] for r in rows] == [comp.column[q["gold_page"]] for q in comp.queries]
        assert {c["condition"] for c in comp.captures} == set(CONDITIONS[name])
        for f in comp.files.values():
            assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and f["size"] > 0
    assert pins["check_sets"]["smoke"]["files"] == 52 and pins["check_sets"]["pixel_sample"]["captures"] == 72


def test_redacted_rows_carry_no_text_hash(track):
    for comp in track.components.values():
        for q in comp.queries:
            assert set(q) <= {"qid", "qtype", "gold_page", "sets", "text", "text_parts", "rebuild"}
            if q["text"] is None:
                assert all(set(r) == {"file", "page" if comp.name == "C1" else "member", "path", "start", "end"}
                           for r in q["rebuild"])
                assert any(isinstance(p, int) for p in q["text_parts"])


def _cpt():
    path = REPO / "docs" / "release" / "check_public_tree.py"
    if not path.is_file():
        pytest.skip("the public scanner is not in this tree")
    import sys

    name = "rc_check_public_tree"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod                    # dataclasses need the module registered while it loads
        spec.loader.exec_module(mod)
    return sys.modules[name]


def test_public_scanner_content_checks_pass_on_every_file():
    cpt = _cpt()
    terms, _ = cpt.clean_terms(cpt.machine_terms(REPO) + cpt.env_terms())
    scanner = cpt.TermScanner(terms)
    report = cpt.Report()
    finder = cpt.load_find_placeholders()
    assert not isinstance(finder, str)
    for p in sorted(DATA.rglob("*")):
        if not p.is_file():
            continue
        rel = "realcapture/" + p.relative_to(DATA).as_posix()
        data = p.read_bytes()
        text = data.decode("utf-8")
        low, lines = text.lower(), cpt.Lines(text)
        assert len(data) < cpt.MAX_FILE_BYTES
        cpt.check_private_terms(rel, data, False, scanner, report)
        cpt.check_paths(rel, text, low, lines, report)
        if p.suffix in (".json", ".jsonl"):
            cpt.check_json_ids(rel, text, lines, report)
        cpt.check_secrets(rel, text, low, lines, report)
        cpt.check_emails(rel, text, lines, report, set(cpt.ALLOWED_EMAILS))
        if p.suffix == ".json":
            for lineno, token in finder(text):
                report.add("FAIL", "placeholders", rel, token, lineno)
    assert [f"{f.check} {f.path}" for f in report.findings if f.severity == "FAIL"] == []


# words that must never appear in a public file of the check (built from fragments, so this file does not match)
BANNED = [re.compile(r"\bws[_-]v\b", re.I), re.compile(r"\bstage_?[12]\b", re.I), re.compile("v1" + "_1"),
          re.compile(r"\bH-" + r"V\d"), re.compile(r"\bPS-" + r"V\b"), re.compile(r"\bhv" + r"2\b", re.I),
          re.compile("pre" + "spec", re.I), re.compile("pre-?" + "regist", re.I), re.compile("free" + "ze", re.I),
          re.compile(r"\bX" + r"3\b"), re.compile("data_cache/" + "ws"), re.compile("docs/" + "v1"),
          re.compile("docs/" + "release"), re.compile("release" + "_bundle"), re.compile(r"\." + "secrets"),
          re.compile(r"[A-Za-z]:[\\/]+" + "Users", re.I), re.compile("App" + "Data")]
PUBLIC_FILES = (sorted((REPO / "src" / "docrobust" / "realcapture").glob("*.py"))
                + [REPO / "scripts" / "run_realcapture.py"] + sorted(p for p in DATA.rglob("*") if p.is_file())
                + [REPO / "tests" / f"test_realcapture_{n}.py" for n in ("scoring", "pixels", "fetch", "runner", "data")])


def test_no_private_words_in_public_files():
    hits = []
    for p in PUBLIC_FILES:
        text = p.read_text(encoding="utf-8")
        for rx in BANNED:
            m = rx.search(text)
            if m:
                hits.append(f"{p.relative_to(REPO).as_posix()}: {rx.pattern}")
    assert hits == []


def test_reference_systems_are_the_twelve_visual_leaderboard_entries(track):
    visual = {}
    for d in sorted((REPO / "leaderboard" / "submissions").iterdir()):
        f = d / "submission.toml"
        if f.is_file():
            mid = tomllib.loads(f.read_text(encoding="utf-8"))["model_id"]
            if not mid.startswith("ocr/"):
                visual[mid] = d.name
    for comp in track.components.values():
        ref = comp.reference
        assert ref["protocol"] == PROTOCOL and ref["data_version"] == track.data_version
        assert {s["model_id"]: s["leaderboard_folder"] for s in ref["systems"]} == visual
        assert len(ref["fleet_mean"]["model_ids"]) == 10
        assert sum(s["in_fleet_mean"] for s in ref["systems"]) == 10
        assert set(comp.scores()) == {s["row"] for s in ref["systems"]}
        for s in ref["systems"]:
            assert s["runs"] and all(r["pass"] in ("pool", "capture") for r in s["runs"])
            assert "R_ci95" not in json.dumps(s["per_condition"])


def test_verify_reference_is_exact(track):
    from docrobust.realcapture.report import verify_reference

    ok, problems, counts = verify_reference(track)
    assert ok and problems == [] and sum(counts.values()) == 584


def test_self_test_is_exact_for_one_system_per_component(track, tmp_path):
    pytest.importorskip("torch")
    from docrobust.realcapture.cli import run_self_test

    rows = {c: comp.reference["systems"][0]["row"] for c, comp in track.components.items()}
    ok, problems, counts = run_self_test(track, rows, tmp_path, log=lambda m: None)
    assert ok and problems == [] and set(counts) == {f"{c}/{r}" for c, r in rows.items()}
    assert np.all([n > 20 for n in counts.values()])
