#!/usr/bin/env python3
"""Write leaderboard/answer_key.json: which pages answer which question, as numbers only.

The free check needs it to work out a submitted model's scores again. Questions are numbered in the order of their ids,
pages in the order of theirs (plain text order, the same on every computer). It holds no question text and no page name.

    python leaderboard/tools/build_answer_key.py [--corpora data_cache/corpora]

Sources: the relevance labels of ViDoRe V3 (CC BY 4.0) and REAL-MM-RAG FinSlides (CDLA-Permissive-2.0) at the pinned
revisions, and the look-alike pages of Degradis (CC BY 4.0).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LB))
import build_leaderboard as bl  # noqa: E402
from lookalike_accuracy import primary_queries  # noqa: E402


def page_ids(folder):
    return sorted(p.stem for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def build(corpora):
    hard = {}
    for s, facts in bl.HARD.items():
        number = {p: i for i, p in enumerate(page_ids(Path(corpora) / s))}
        graded = {}
        for row in bl.read_jsonl(Path(corpora) / s / "qrels.jsonl"):
            graded.setdefault(row["qid"], {})[row["image_id"]] = int(row.get("rel", 1))
        answers = [sorted([number[p], g] for p, g in graded[q].items() if g > 0) for q in sorted(graded)]
        if len(number) != facts["n_docs"] or len(answers) != facts["n_queries"] or not all(answers):
            raise SystemExit(f"{s}: {len(number)} pages and {len(answers)} questions; the export is not complete")
        hard[s] = {"n_docs": len(number), "answers": answers}
    folder = Path(corpora) / bl.TC
    number = {p: i for i, p in enumerate(page_ids(folder))}
    families, answers = {}, []
    for _, page, siblings in sorted(primary_queries(folder)):
        pages = tuple(sorted(number[p] for p in (page, *siblings)))
        families.setdefault(pages, len(families))
        answers.append([families[pages], pages.index(number[page])])
    return {"hard": hard, "lookalike": {"families": [list(f) for f in families], "answers": answers}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", default="data_cache/corpora")
    key = build(ap.parse_args().corpora)
    bl.ANSWER_KEY.write_text(json.dumps(key, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {bl.ANSWER_KEY} ({bl.ANSWER_KEY.stat().st_size / 1000:.0f} kB)")
