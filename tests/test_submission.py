"""`degradis run / submit / recheck`: what is run, what is sent, and what the quick re-check finds."""
from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import docrobust.corruptions  # noqa: F401  -- before torch on Windows
import docrobust.submission as sub
from docrobust.submission import cli, loaders, recheck, run, submit

ROOT = Path(__file__).resolve().parents[1]
bl = sub.board()
TOY = str(ROOT / "examples" / "quickstart_retriever.py")
REV = "1" * 40


def args(*words):
    return cli.parser().parse_args(words)


def chosen(*words):
    return run.selection(args("run", "--model", "x", *words))


@pytest.mark.parametrize("words, runs, images", [
    ((), 18, 46_998),
    (("--level", "full"), 100, 261_100),
    (("--parts", "hard", "lookalike"), 22, 53_398),
    (("--parts", "vidore"), 80, 53_832),
    (("--parts", "all", "--level", "full"), 640, 670_821),
    (("--subsets", "docvqa", "--conditions", "motion_blur:4"), 2, 1_000),
])
def test_the_chosen_parts(words, runs, images):
    cells = chosen(*words)
    assert len(cells) == len(set(cells)) == runs
    assert sum(bl.ALL_SUBSETS[s]["n_docs"] for s, _ in cells) == images


def test_a_wrong_name_is_refused_with_the_possible_ones():
    with pytest.raises(SystemExit, match="motion_blr.*(?s:.)*motion_blur"):
        chosen("--conditions", "motion_blr:4")


def test_real_photos_wait_for_the_terms_before_anything_runs(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(run, "run_folder", lambda *a: tmp_path)
    monkeypatch.setattr(run, "run_benchmark", lambda *a: pytest.fail("started"))
    assert cli.main(["run", "--model", "toy/grid-maxsim", "--file", TOY, "--parts", "all"]) == 2
    assert "--accept-terms" in capsys.readouterr().out


# ------------------------------------------------------------------ loaders

def test_own_file():
    spec, used = loaders.resolve("toy/grid-maxsim", file=TOY, revision=REV)
    assert used == "own file" and spec["revision"] == REV and list(loaders.MODEL_SPECS) == ["toy_grid-maxsim"]
    with pytest.raises(SystemExit, match="must hold one entry"):
        loaders.resolve("other/model", file=TOY, revision=REV)


def test_our_systems_keep_their_own_loader_and_commit():
    spec, used = loaders.resolve("ModernVBERT/colmodernvbert")
    assert used == "degradis" and len(spec["revision"]) == 40


PAGES = [np.full((8, 8, 3), v, np.uint8) for v in (10, 20, 30)]


def test_mteb_loader_with_a_stand_in(monkeypatch):
    """MTEB's interface as a stand-in: batches with .dataset.features, padded multi-vector output, MaxSim."""
    import torch

    class Model:
        def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type, **kwargs):
            column = "image" if prompt_type == "document" else "text"
            assert column in inputs.dataset.features and len(inputs) == 2
            out = []
            for batch in inputs:
                for x in batch[column]:
                    v = float(x.getpixel((0, 0))[0] if column == "image" else len(x))
                    out.append(torch.tensor([[v, 1.0], [0.0, 0.0]]))  # the second row is padding
            return torch.stack(out)

    mteb = types.ModuleType("mteb")
    mteb.get_model_meta = lambda *a, **k: types.SimpleNamespace(similarity_fn_name="MaxSim", revision="2" * 40)
    mteb.get_model = lambda *a, **k: Model()
    mteb.get_task = lambda name: types.SimpleNamespace(metadata=name)
    mteb_types = types.ModuleType("mteb.types")
    mteb_types.PromptType = str
    monkeypatch.setitem(sys.modules, "mteb", mteb)
    monkeypatch.setitem(sys.modules, "mteb.types", mteb_types)
    monkeypatch.setattr(loaders.metadata, "version", lambda name: "2.0")
    spec, used = loaders.resolve("some/model")
    assert used == "MTEB 2.0" and spec["revision"] == "2" * 40  # the commit MTEB knows, not the newest one
    with pytest.raises(SystemExit, match="only at commit"):
        loaders.resolve("some/model", revision=REV)
    model = loaders.build(spec)
    pages = model.embed_pages(PAGES, batch_size=2)
    assert model.scoring == "maxsim" and [p.tolist() for p in pages] == [[[10.0, 1.0]], [[20.0, 1.0]], [[30.0, 1.0]]]
    assert len(model.embed_queries(["a", "bb", "ccc"], batch_size=2)) == 3


def test_sentence_transformers_with_a_stand_in(monkeypatch):
    seen = {}

    class Model:
        similarity_fn_name = "cosine"

        def __init__(self, name, revision=None, device=None, trust_remote_code=False):
            seen.update(name=name, revision=revision, trust=trust_remote_code)

        encode_query = encode_document = lambda self, items, **k: np.array([[3.0, 4.0]] * len(items), np.float32)

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = Model
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    spec, used = loaders.resolve("some/model", "sentence-transformers", revision=REV)
    model = loaders.build(spec)
    assert used.startswith("Sentence Transformers") and seen == {"name": "some/model", "revision": REV, "trust": False}
    assert model.scoring == "dot" and np.allclose(model.embed_pages(PAGES)[0].numpy(), [0.6, 0.8], atol=1e-3)


# ------------------------------------------------------------------ submit

@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A finished hard-set run with random scores (with many ties), scored by the harness's own metric code."""
    from docrobust.retrieval import matrices as M
    from docrobust.retrieval.runner import _metric_row

    folder = tmp_path_factory.mktemp("runs") / "some__model"
    key = json.loads(bl.ANSWER_KEY.read_text(encoding="utf-8"))["hard"]
    rng = np.random.default_rng(0)
    rows = []
    for s, facts in bl.HARD.items():
        docids = [f"{s}_p{i:05d}" for i in range(facts["n_docs"])]
        qids = [f"{s}_q{i:05d}" for i in range(facts["n_queries"])]
        qrels = {q: {docids[p]: g for p, g in a} for q, a in zip(qids, key[s]["answers"])}
        scores = rng.integers(0, 60, (len(qids), len(docids))).astype(np.float16)
        for i, a in enumerate(key[s]["answers"]):
            scores[i, [p for p, _ in a]] += 30
        order = rng.permutation(len(docids))  # the pages need not be in order
        M.save_score_matrix(folder / "matrices", model_id="some/model", subset_key=s, condition=sub.condition("clean"),
                            scores=scores[:, order], qids=qids, docids=[docids[i] for i in order],
                            upstream_revision=facts["upstream_revision"])
        here = folder / "matrices" / "some__model" / s
        for c in bl.RANK_CONDS[1:]:  # the same scores for every condition
            for end in ("npz", "json"):
                shutil.copyfile(here / f"clean.{end}", here / f"{c.replace(':', '_s')}.{end}")
        best = {q: {docids[j]: float(v[j]) for j in np.flatnonzero(v >= np.sort(v)[-11])} for q, v in zip(qids, scores)}
        metrics = _metric_row(best, qrels, n_docs=len(docids))  # the best eleven and everything tied with them
        for c in bl.RANK_CONDS:
            rows.append({"ts": "2027-01-02T00:00:00+00:00", "model_id": "some/model", "subset": s, "condition": c,
                         "n_queries": len(qids), "n_queries_dropped": 0, "n_docs": len(docids), "source": "shard",
                         "metrics": metrics, "scoring": "maxsim", "batch_size": 4,
                         "versions": {"taxonomy_version": "1.0", "corruption_code_version": "0.1.0",
                                      "upstream_revision": facts["upstream_revision"], "model_revision": REV},
                         "execution": {"hostname": "MY-COMPUTER", "pod_id": "secret-pod"}})
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"model": "some/model", "model_id": "some/model", "revision": REV,
                                                 "loader": "own file"}), encoding="utf-8")
    (folder / "model_code.py").write_text("# my model\n", encoding="utf-8")
    return folder


FORM = ("--backbone", "Qwen2-VL-2B", "--parameters", "2.2", "--license", "MIT", "--url", "https://huggingface.co/some/model",
        "--submitted-by", "Team", "--hard-set-test-overlap", "no", "--vidore-v1-test-overlap", "unknown",
        "--corruption-augmented-training", "no")


def test_submit_makes_an_entry_that_passes_the_check(finished, monkeypatch, capsys):
    monkeypatch.setattr(submit, "run_folder", lambda model: finished)
    monkeypatch.setattr(submit, "model_page", lambda model: {})
    before = sorted(p.name for p in bl.SUBMISSIONS.iterdir())
    assert cli.main(["submit", "--model", "some/model", *FORM, "--send", "none"]) == 0
    out = capsys.readouterr().out
    assert "all checks passed" in out and "recalculated from the ten best pages" in out
    text = (finished / "submission.json").read_text(encoding="utf-8")
    entry = json.loads(text)
    assert "MY-COMPUTER" not in text and "secret-pod" not in text
    assert entry["model_code"] == "# my model\n" and entry["slug"] == "model"
    assert sorted(p.name for p in bl.SUBMISSIONS.iterdir()) == before  # the repository itself is untouched


def test_nothing_is_sent_without_a_yes(finished, monkeypatch, capsys):
    monkeypatch.setattr(submit, "run_folder", lambda model: finished)
    monkeypatch.setattr(submit, "model_page", lambda model: {})
    monkeypatch.setattr(submit, "send_pull_request", lambda *a: pytest.fail("sent"))
    monkeypatch.setattr(submit.webbrowser, "open", lambda *a: pytest.fail("opened"))
    assert cli.main(["submit", "--model", "some/model", *FORM, "--send", "pull-request"]) == 0
    assert "Nothing was sent" in capsys.readouterr().out


def test_wrong_answers_are_asked_again_and_can_be_changed_later(finished, monkeypatch, capsys):
    monkeypatch.setattr(submit, "run_folder", lambda model: finished)
    monkeypatch.setattr(submit, "model_page", lambda model: {"license": "mit"})
    monkeypatch.setattr(submit.sys.stdin, "isatty", lambda: True, raising=False)
    (finished / "answers.json").unlink(missing_ok=True)

    def user(*answers):
        typed = iter(answers)
        monkeypatch.setattr("builtins.input", lambda question: next(typed))
        assert cli.main(["submit", "--model", "some/model", "--send", "none"]) == 0
        assert next(typed, None) is None  # every answer was asked for
        return json.loads((finished / "submission.json").read_text(encoding="utf-8"))["form"]

    first = user("", "Qwen2-VL-2B", "two", "2.2", "", "my page", "https://huggingface.co/some/model", "Team", "maybe", "no", "no",
                 "no")
    assert 'license = "mit"' in first and "parameters_billion = 2.2" in first and "Please type a number" in capsys.readouterr().out
    second = user("", "", "3", "", "", "", "", "", "")  # Enter keeps the earlier answer
    assert second == first.replace("parameters_billion = 2.2", "parameters_billion = 3.0")


def test_without_a_terminal_a_missing_answer_is_named(finished, monkeypatch):
    monkeypatch.setattr(submit, "run_folder", lambda model: finished)
    monkeypatch.setattr(submit, "model_page", lambda model: {})
    monkeypatch.setattr(submit.sys.stdin, "isatty", lambda: True, raising=False)  # as Windows says

    def nobody(question):
        raise EOFError

    monkeypatch.setattr("builtins.input", nobody)
    (finished / "answers.json").unlink(missing_ok=True)
    with pytest.raises(SystemExit, match="missing: --backbone"):
        cli.main(["submit", "--model", "some/model", "--send", "none"])


def test_an_unfinished_run_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(submit, "run_folder", lambda model: tmp_path)
    with pytest.raises(SystemExit, match="degradis run --parts hard"):
        cli.main(["submit", "--model", "some/model"])


# ------------------------------------------------------------------ recheck

def test_the_quick_recheck_tells_honest_from_invented():
    rng = np.random.default_rng(1)
    honest, other, moved = [], [], []
    for _ in range(20):
        true = np.sort(rng.normal(size=10))[::-1]
        again = list(true + rng.normal(0, 0.05, 10))  # the same model on another machine
        honest.append(recheck.compare(list(range(10)), again, {1: 1}))
        other.append(recheck.compare(list(range(10)), list(rng.permutation(true)), {1: 1}))
        moved.append(recheck.compare([9, *range(9)], [again[i] for i in (9, *range(9))], {9: 1}))
    assert recheck.verdict(honest)[0]
    assert not recheck.verdict(other)[0]
    assert not recheck.verdict(moved)[0]
