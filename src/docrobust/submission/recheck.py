"""`degradis recheck`: a quick test, on a random sample, of whether an entry's results come from the model it names.

Every entry lists the model's ten best pages for each question. For 20 random pairs of a question and a condition, this
reads only those ten pages again with the named model and looks at two things:

1. Does the model put the ten pages in the order the entry gives? (share of page pairs in the same order)
2. Does its own order give the same score? (nDCG@5 of the entry's order minus nDCG@5 of the model's order, on average)

The pass marks come from a simulation with the stored scores of 15 visual systems.
It finds invented results, another model's results, and lists with the right page moved up everywhere. It cannot find small
changes to a few questions, and it cannot tell whether the model was trained on the test pages.
"""
from __future__ import annotations

import io
import json
import random
import tempfile
import tomllib
from pathlib import Path

import numpy as np

from docrobust.submission import CORPORA, board, loaders
from docrobust.submission.run import JPEG_QUALITY, get_clean_pages

SAME_ORDER = 0.80
SCORE_GAP = 0.10


def damaged(subset: str, page, label: str) -> np.ndarray:
    """One page as the benchmark stores it: damaged, then saved as a JPEG."""
    from PIL import Image

    from docrobust.calibration.table import load_page
    from docrobust.data.loader import as_array, corrupt_page

    image = as_array(load_page(page.path))
    name, _, level = label.partition(":")
    if name == "clean":
        return image
    out, _ = corrupt_page(subset, page.image_id, image, name, int(level))
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="JPEG", quality=JPEG_QUALITY)
    return np.asarray(Image.open(buf).convert("RGB"))


def compare(claimed: list[int], scores: list[float], answers: dict[int, int]) -> tuple[float, float]:
    """(share of page pairs in the claimed order, claimed minus recomputed nDCG@5) for one question."""
    n = len(claimed)
    same = np.mean([scores[i] >= scores[j] for i in range(n) for j in range(i + 1, n)])
    mine = [claimed[i] for i in sorted(range(n), key=lambda i: -scores[i])]
    bl = board()
    return float(same), bl.ndcg5(claimed, answers) - bl.ndcg5(mine, answers)


def verdict(results: list[tuple[float, float]]) -> tuple[bool, float, float]:
    same, gap = np.mean(results, axis=0)
    return bool(same >= SAME_ORDER and abs(gap) <= SCORE_GAP), float(same), float(gap)


def main(args) -> int:
    from docrobust.retrieval.base import score_matrix
    from docrobust.retrieval.corpus import load_dataset_dir

    bl = board()
    folder = Path(args.entry) if Path(args.entry).is_dir() else bl.SUBMISSIONS / args.entry
    if not (folder / "rankings.json").is_file():
        raise SystemExit(f"{folder} has no rankings.json; only entries made with `degradis submit` can be re-checked")
    meta = tomllib.loads((folder / "submission.toml").read_text(encoding="utf-8"))
    lists = json.loads((folder / "rankings.json").read_text(encoding="utf-8"))["top10"]
    key = json.loads(bl.ANSWER_KEY.read_text(encoding="utf-8"))["hard"]
    own = folder / "model_code.py.txt"
    if (own.is_file() or args.trust_remote_code) and not args.allow_code:
        raise SystemExit("This entry runs Python code written by its submitter. Read it first"
                         + (f" ({own})" if own.is_file() else " (on the model's page)")
                         + ", then use --allow-code, best on a rented computer without your passwords.")
    with tempfile.TemporaryDirectory() as tmp:
        file = None
        if own.is_file():
            file = Path(tmp) / "model_code.py"
            file.write_text(own.read_text(encoding="utf-8"), encoding="utf-8")
        loader = {"MTEB": "mteb", "Sentence": "sentence-transformers", "degradis": "degradis"}.get(
            str(meta.get("loader", "")).partition(" ")[0], "auto")
        spec, _ = loaders.resolve(meta["model_id"], loader, file, meta["revision"] or None, args.trust_remote_code)
        model = loaders.build(spec, args.device, args.dtype)
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(10**6)
    rng = random.Random(seed)
    cells = [(s, c) for s in bl.HARD for c in bl.RANK_CONDS]
    print(f"{meta['name']}, commit {meta['revision']}: {args.questions} random samples of ten pages (seed {seed})", flush=True)
    data, results = {}, []
    for i in range(args.questions):
        subset, label = rng.choice(cells)
        if subset not in data:
            get_clean_pages(subset)
            d = load_dataset_dir(CORPORA, subset)
            # all questions, in the order and in the groups of 16 of the run: some models give a question other vectors
            # when it is alone or in another group
            questions = model.embed_queries([d.queries[q] for q in sorted(d.queries)], batch_size=16)
            data[subset] = sorted(d.pages, key=lambda p: p.image_id), questions
        pages, questions = data[subset]
        n = rng.randrange(len(questions))
        claimed = lists[subset][label][n]
        images = [damaged(subset, pages[p], label) for p in claimed]
        vectors = model.embed_pages(images, batch_size=args.batch_size or 2)
        scores = score_matrix([questions[n]], vectors, model.scoring).numpy()[0]
        results.append(compare(claimed, [float(x) for x in scores], dict(map(tuple, key[subset]["answers"][n]))))
        print(f"  {i + 1:2d}  {subset}  {label:18s} same order {results[-1][0]:.2f}   score gap {results[-1][1]:+.2f}", flush=True)
    good, same, gap = verdict(results)
    print(f"Pages in the same order: {same:.3f} (needs at least {SAME_ORDER})\n"
          f"Score in the entry minus score found here: {gap:+.3f} (may differ by {SCORE_GAP})\n"
          + ("PASSED: the results fit the named model." if good else
             "FAILED: these results do not fit the named model. Before you conclude anything, check that the settings are the "
             "submitter's (loader, page size, number format)."))
    return 0 if good else 1
