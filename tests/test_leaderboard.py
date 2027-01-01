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
    assert "is on the leaderboard twice" in summary


# ------------------------------------------------------------------ `degradis submit`: levels, rankings.json, unpacking

def ranked_run(model_id="test/synthetic"):
    """A run whose scores follow from its ten best pages: the best page first for two questions of three."""
    key = json.loads(bl.ANSWER_KEY.read_text(encoding="utf-8"))["hard"]
    rows = synthetic_rows(model_id=model_id, conds=bl.HEAVY)
    top = {s: {} for s in bl.HARD}
    for r in rows:
        k = key[r["subset"]]
        lists = []
        for i, a in enumerate(k["answers"]):
            right = [p for p, _ in sorted(a, key=lambda x: -x[1])]
            others = [p for p in range(40) if p not in right]
            lists.append(((right if i % 3 else []) + others)[:10])
        top[r["subset"]][r["condition"]] = lists
        r["metrics"]["ndcg@5"] = sum(bl.ndcg5(x, dict(map(tuple, a))) for x, a in zip(lists, k["answers"])) / len(lists)
    return rows, {"model_id": model_id, "revision": REV, "top10": top}


def entry_of(data, slug="test-synthetic"):
    return next(e for e in data["entries"] if e["slug"] == slug)


def test_scores_are_recalculated_from_the_ten_best_pages(monkeypatch, tmp_path):
    rows, rankings = ranked_run()
    sub = make_tree(tmp_path, rows)
    (sub / "test-synthetic" / "rankings.json").write_text(json.dumps(rankings), encoding="utf-8")
    code, data, _ = run(monkeypatch, sub, tmp_path)
    assert code == 0 and entry_of(data)["verification"] == "recalculated"
    assert entry_of(data)["levels"] == {"hard": "main"}


@pytest.mark.parametrize("break_it, message", [
    (lambda r: r["top10"]["realmmrag_finslides"]["clean"][5].reverse(), "the ten best pages give nDCG@5"),
    (lambda r: r["top10"]["realmmrag_finslides"]["rotation:4"].pop(), "needs ten different page numbers"),
    (lambda r: r["top10"]["realmmrag_finslides"]["rotation:4"][0].__setitem__(1, r["top10"]["realmmrag_finslides"]["rotation:4"][0][0]),
     "needs ten different page numbers"),
    (lambda r: r["top10"]["realmmrag_finslides"]["rotation:4"][0].__setitem__(1, 999999), "needs ten different page numbers"),
    (lambda r: r.__setitem__("revision", "2" * 40), "another revision"),
    (lambda r: r.pop("top10"), "not in the format"),
])
def test_rankings_that_do_not_fit_are_rejected(monkeypatch, tmp_path, break_it, message):
    rows, rankings = ranked_run()
    break_it(rankings)
    sub = make_tree(tmp_path, rows)
    (sub / "test-synthetic" / "rankings.json").write_text(json.dumps(rankings), encoding="utf-8")
    code, _, summary = run(monkeypatch, sub, tmp_path)
    assert code == 1 and message in summary


def test_recalculated_cannot_be_claimed(monkeypatch, tmp_path):
    sub = make_tree(tmp_path, meta_overrides={'verification = "self-reported"': 'verification = "recalculated"'})
    code, _, summary = run(monkeypatch, sub, tmp_path)
    assert code == 1 and "'verification' must be one of" in summary


@pytest.mark.parametrize("hard", bl.LEVELS)
@pytest.mark.parametrize("vidore", [None, *bl.LEVELS])
@pytest.mark.parametrize("lookalike", [None, *bl.LEVELS])
def test_every_mix_of_parts_and_levels_gets_a_level_the_check_accepts(hard, vidore, lookalike):
    chosen = {k: v for k, v in (("hard", hard), ("vidore", vidore), ("lookalike", lookalike)) if v}
    cells = {(s, c) for p, level in chosen.items() for s in bl.PARTS[p] for c in bl.needed(p, level)}
    assert bl.part_levels(cells) == chosen
    level = bl.entry_level(cells)
    assert level == min(chosen.values(), key=bl.LEVELS.index)
    assert all((s, c) in cells for p in chosen for s in bl.PARTS[p] for c in bl.needed(p, level))


@pytest.mark.parametrize("condition, refused", [("motion_blur:4", False), ("ink_bleed:4", True)])
def test_pages_that_are_not_the_benchmarks_are_noticed(monkeypatch, tmp_path, condition, refused):
    """Blurred pages can differ a little on another kind of machine (a note); pages with ink bleed never do."""
    rows = synthetic_rows(conds=bl.HEAVY)
    known = {k: next(iter(v)) for k, v in bl.known_pages().items()}
    for r in rows:
        if r["condition"] != "clean":
            r["shard"] = {"seed_checksum_sha256": known[(r["subset"], r["condition"])]}
    next(r for r in rows if r["condition"] == condition)["shard"] = {"seed_checksum_sha256": "0" * 64}
    code, data, summary = run(monkeypatch, make_tree(tmp_path, rows), tmp_path)
    assert code == int(refused)
    if refused:
        assert "these are not the benchmark's damaged pages" in summary
    else:
        assert len(entry_of(data)["page_notes"]) == 1


def packed(tmp_path, **changes):
    rows, rankings = ranked_run()
    meta = (make_tree(tmp_path / "form", rows) / "test-synthetic" / "submission.toml").read_text(encoding="utf-8")
    d = {"format": bl.PACK_FORMAT, "slug": "from-the-form", "form": meta, "results": rows, "rankings": rankings, **changes}
    path = tmp_path / "submission.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    return path


def test_the_uploaded_file_becomes_an_entry(monkeypatch, tmp_path, capsys):
    path = packed(tmp_path, model_code="print('never run')\n")
    shutil.copytree(bl.SUBMISSIONS, tmp_path / "submissions")
    monkeypatch.setattr(bl, "SUBMISSIONS", tmp_path / "submissions")
    assert bl.main(["unpack", str(path)]) == 0
    assert capsys.readouterr().out.strip() == "from-the-form"
    assert {f.name for f in (tmp_path / "submissions" / "from-the-form").iterdir()} == {
        "submission.toml", "results.jsonl", "rankings.json", "model_code.py.txt"}
    report = tmp_path / "report.md"
    assert bl.main(["--about", "from-the-form", "--summary", str(report), "--out", str(tmp_path / "lb.json")]) == 0
    assert "all checks passed" in report.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="already on the leaderboard"):
        bl.main(["unpack", str(path)])

    # the same model again under a name that comes first in the alphabet: the answer must not say that all is well
    again = json.loads(path.read_text(encoding="utf-8")) | {"slug": "a-copy"}
    path.write_text(json.dumps(again), encoding="utf-8")
    assert bl.main(["unpack", str(path)]) == 0
    assert bl.main(["--about", "a-copy", "--summary", str(report), "--out", str(tmp_path / "lb.json")]) == 1
    assert "1 problem(s)" in report.read_text(encoding="utf-8") and "twice" in report.read_text(encoding="utf-8")


@pytest.mark.parametrize("changes", [
    {"slug": "../../outside"}, {"slug": "Upper"}, {"slug": "a; rm -rf x"}, {"format": "other"}, {"results": "text"},
    {"form": 'verification = "verified"'}, {"form": "not toml ["}, {"model_code": 5}])
def test_a_bad_uploaded_file_is_refused_before_anything_is_written(monkeypatch, tmp_path, changes):
    path = packed(tmp_path, **changes)
    (tmp_path / "submissions").mkdir()
    monkeypatch.setattr(bl, "SUBMISSIONS", tmp_path / "submissions")
    with pytest.raises(SystemExit, match="not a file written by"):
        bl.main(["unpack", str(path)])
    assert not list((tmp_path / "submissions").iterdir())
