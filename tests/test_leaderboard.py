"""The leaderboard builder: the paper's entries reproduce the paper, and the submission checks catch bad runs."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leaderboard"))
import build_leaderboard as bl  # noqa: E402

REV = "1" * 40
DSE = "MrLight/dse-qwen2-2b-mrl-v1"


def synthetic_rows(model_id="test/synthetic", source=DSE, subsets=bl.HARD, conds=bl.CONDS):
    """Harness-style rows that copy a paper system's nDCG@5 values, with the stamps a real run carries."""
    stores = bl.paper_rows()
    rows = []
    for subset, facts in subsets.items():
        for cond in ["clean", *([] if subset in bl.V1 else [bl.CLEAN_JPEG]), *conds]:
            rows.append({
                "model_id": model_id, "subset": subset, "condition": cond,
                "n_queries": facts["n_queries"], "n_docs": facts["n_docs"], "n_queries_dropped": None,
                "metrics": {"ndcg@5": stores[(source, subset, cond)]},
                "versions": {"taxonomy_version": "1.0", "corruption_code_version": "0.1.0",
                             "upstream_revision": facts["upstream_revision"], "model_revision": REV},
            })
    return rows


def make_tree(tmp_path, rows=None, meta_overrides=None, slug="test-synthetic"):
    sub = tmp_path / "submissions"
    shutil.copytree(bl.SUBMISSIONS, sub)
    folder = sub / slug
    folder.mkdir()
    meta = (bl.LB / "submission_template.toml").read_text(encoding="utf-8")
    meta = meta.replace('model_id = "org/model-name"', 'model_id = "test/synthetic"')
    meta = meta.replace('revision = "0000000000000000000000000000000000000000"', f'revision = "{REV}"')
    meta = meta.replace("My Retriever 2B", "Synthetic").replace("https://huggingface.co/org/model-name", "https://huggingface.co/test/synthetic")
    meta = meta.replace("Your Name (@your-github-handle)", "Test")
    for old, new in (meta_overrides or {}).items():
        assert old in meta
        meta = meta.replace(old, new)
    (folder / "submission.toml").write_text(meta, encoding="utf-8")
    with open(folder / "results.jsonl", "w", encoding="utf-8") as fh:
        for r in synthetic_rows() if rows is None else rows:
            fh.write(json.dumps(r) + "\n")
    return sub


def run(monkeypatch, sub, tmp_path):
    monkeypatch.setattr(bl, "SUBMISSIONS", sub)
    out = tmp_path / "lb.json"
    summary = tmp_path / "summary.md"
    code = bl.main(["--out", str(out), "--summary", str(summary)])
    return code, json.loads(out.read_text(encoding="utf-8")), summary.read_text(encoding="utf-8")


def test_paper_entries_reproduce_the_paper(monkeypatch, tmp_path):
    code, data, summary = run(monkeypatch, bl.SUBMISSIONS, tmp_path)
    assert code == 0, summary
    assert sum(e["verification"] == "paper" for e in data["entries"]) == 15
    assert "the paper's numbers are reproduced" in summary
    ranked = sorted((e for e in data["entries"] if e["kind"] == "visual" and e["verification"] == "paper"),
                    key=lambda e: -e["hard"]["heavy"])
    assert len(ranked) == 12 and all(e["vidore"]["heavy"] is not None for e in ranked)  # every visual system has a rank
    assert round(ranked[0]["hard"]["heavy"], 2) == 0.58  # the paper's best score under heavy damage on the hard set


def test_valid_submission_is_scored_like_its_source(monkeypatch, tmp_path):
    rows = synthetic_rows(subsets={**bl.HARD, **bl.V1})
    code, data, summary = run(monkeypatch, make_tree(tmp_path, rows=rows), tmp_path)
    assert code == 0, summary
    by = {e["model_id"]: e for e in data["entries"]}
    mine, dse = by["test/synthetic"], by[DSE]
    for key in ("clean", "damaged", "heavy", "mean_r", "mean_r_s24", "r_defocus_s4", "retr_mce", "rel_mce"):
        assert mine["vidore"][key] == pytest.approx(dse["vidore"][key], abs=1e-9), key
    for key in ("clean_d1", "clean_d2", "damaged", "heavy", "mean_r", "r_defocus_s4"):
        assert mine["hard"][key] == pytest.approx(dse["hard"][key], abs=1e-9), key
    assert mine["verification"] == "self-reported"


def test_every_visual_system_has_a_rank_and_the_newer_ones_need_no_full_grid(monkeypatch, tmp_path):
    _, data, _ = run(monkeypatch, bl.SUBMISSIONS, tmp_path)
    by = {e["model_id"]: e for e in data["entries"]}
    assert all(e["hard"]["heavy"] is not None for e in data["entries"] if e["kind"] == "visual")
    for mid, score, r in (("tencent/EVIE-8B", 0.615, 0.748), ("UCSC-VLAA/OpenEmbed-9B", 0.510, 0.740),
                          ("nvidia/Nemotron-3.5-Embed-8B-BF16", 0.433, 0.577)):  # Table 3 of the paper
        assert round(by[mid]["hard"]["heavy"], 3) == score and round(by[mid]["hard"]["r_heavy"], 3) == r
        assert by[mid]["grid"] == "main" and by[mid]["hard"]["mean_r"] is None and by[mid]["hard"]["damaged"] is None
    assert {e["ranking"] for e in data["entries"]} == {"main", "ocr"}
    assert round(by[DSE]["real_captures"], 3) == 0.991 and by["tencent/EVIE-8B"]["real_captures"] is None


def test_the_main_entry_is_enough_for_the_main_ranking(monkeypatch, tmp_path):
    code, data, summary = run(monkeypatch, make_tree(tmp_path, rows=synthetic_rows(conds=bl.HEAVY)), tmp_path)
    assert code == 0, summary
    by = {e["model_id"]: e for e in data["entries"]}
    mine, dse = by["test/synthetic"]["hard"], by[DSE]["hard"]
    assert mine["heavy"] == pytest.approx(dse["heavy"], abs=1e-9) and mine["r_heavy"] == pytest.approx(dse["r_heavy"], abs=1e-9)
    assert mine["mean_r"] is None and mine["damaged"] is None


REAL = """
[realcapture]
protocol = "degradis-realcapture-1"
data_version = "6d0e51a3c835d524"
model_revision = "%s"
pixel_exact = true
c1_mean = 0.950000
c1_scanning = 0.99
c1_warping = 0.95
c1_screen = 0.97
c1_illumination = 0.90
c1_skew = 0.94
""" % REV
TRAINED = {'corruption_augmented_training = "no"': 'corruption_augmented_training = "yes"',
           'corruption_training_details = ""': 'corruption_training_details = "All 12 types, made with the Degradis code"'}


def test_models_trained_on_damage_are_ranked_separately(monkeypatch, tmp_path):
    tree = make_tree(tmp_path, meta_overrides=TRAINED)
    with open(tree / "test-synthetic" / "submission.toml", "a", encoding="utf-8") as fh:
        fh.write(REAL)
    code, data, summary = run(monkeypatch, tree, tmp_path)
    assert code == 0, summary
    mine = {e["model_id"]: e for e in data["entries"]}["test/synthetic"]
    assert mine["ranking"] == "trained_on_damage" and mine["real_captures"] == 0.95
    assert "| trained on damaged pages |" in summary


def test_models_trained_on_damage_need_details_and_real_captures(monkeypatch, tmp_path):
    first = {'corruption_augmented_training = "no"': 'corruption_augmented_training = "yes"'}
    code, _, summary = run(monkeypatch, make_tree(tmp_path, meta_overrides=first), tmp_path)
    assert code == 1
    assert "corruption_training_details must say" in summary and "needs the [realcapture] block" in summary


@pytest.mark.parametrize("old, new, message", [
    ("c1_mean = 0.950000", "c1_mean = 0.990000", "not the mean of the conditions"),
    ('data_version = "6d0e51a3c835d524"', 'data_version = "0"', "not an accepted one"),
    (f'model_revision = "{REV}"', f'model_revision = "{"2" * 40}"', "differs from 'revision'"),
    ("c1_skew = 0.94\n", "", "c1_skew"),
])
def test_bad_real_capture_blocks_are_rejected(monkeypatch, tmp_path, old, new, message):
    tree = make_tree(tmp_path)
    assert old in REAL
    with open(tree / "test-synthetic" / "submission.toml", "a", encoding="utf-8") as fh:
        fh.write(REAL.replace(old, new))
    code, _, summary = run(monkeypatch, tree, tmp_path)
    assert code == 1
    assert message in summary


def test_an_unfilled_form_is_rejected(monkeypatch, tmp_path):
    tree = make_tree(tmp_path, meta_overrides={"Synthetic": "My Retriever 2B"})
    code, _, summary = run(monkeypatch, tree, tmp_path)
    assert code == 1 and "still holds the example" in summary


def test_the_hard_set_alone_is_enough(monkeypatch, tmp_path):
    code, data, summary = run(monkeypatch, make_tree(tmp_path), tmp_path)
    assert code == 0, summary
    by = {e["model_id"]: e for e in data["entries"]}
    assert by["test/synthetic"]["vidore"] is None
    assert by["test/synthetic"]["hard"]["heavy"] == pytest.approx(by[DSE]["hard"]["heavy"], abs=1e-9)


@pytest.mark.parametrize("break_it, message", [
    (lambda rows: [r for r in rows if r["condition"] != "motion_blur:4"], "conditions missing"),
    (lambda rows: synthetic_rows(subsets=bl.V1), "hard set, required"),
    (lambda rows: [r for r in rows if r["condition"] != bl.CLEAN_JPEG], "hard set, required"),
    (lambda rows: rows + synthetic_rows(subsets={"tatdqa": bl.V1["tatdqa"]}), "all ten ViDoRe V1 subsets or none"),
    (lambda rows: [dict(r, n_queries=8) if r["subset"] == "realmmrag_finslides" else r for r in rows], "n_queries"),
    (lambda rows: [dict(r, versions=dict(r["versions"], upstream_revision="f" * 40)) for r in rows],
     "upstream_revision"),
    (lambda rows: [dict(r, metrics={"ndcg@5": 1.5}) if r["condition"] == "clean" else r for r in rows],
     "between 0 and 1"),
    (lambda rows: rows + rows[:1], "duplicate row"),
])
def test_bad_runs_are_rejected(monkeypatch, tmp_path, break_it, message):
    code, _, summary = run(monkeypatch, make_tree(tmp_path, rows=break_it(synthetic_rows())), tmp_path)
    assert code == 1
    assert message in summary


def test_paper_status_cannot_be_claimed(monkeypatch, tmp_path):
    sub = make_tree(tmp_path, meta_overrides={'verification = "self-reported"': 'verification = "paper"'})
    code, _, summary = run(monkeypatch, sub, tmp_path)
    assert code == 1
    assert "reserved for the paper's own entries" in summary


def test_duplicate_model_is_rejected(monkeypatch, tmp_path):
    rows = [dict(r, model_id=DSE) for r in synthetic_rows()]
    sub = make_tree(tmp_path, rows=rows, meta_overrides={'model_id = "test/synthetic"': f'model_id = "{DSE}"'})
    code, _, summary = run(monkeypatch, sub, tmp_path)
    assert code == 1
    assert "already on the leaderboard" in summary
