"""`degradis submit`: turn a finished run into a leaderboard entry, check it here, and send it.

The entry is one file, submission.json: the form, the result rows, and the model's ten best pages for each question, from
which the free check on GitHub works out the scores again. Nothing is sent before the user has seen it and said yes.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import webbrowser
from pathlib import Path

import numpy as np

from docrobust.submission import CORPORA, ROOT, board, condition, read_rows, run_folder

REPO = os.environ.get("DEGRADIS_REPO", "utkarsh-lal/degradis")  # another one only for tests
ROW_KEYS = ("model_id", "subset", "condition", "n_queries", "n_queries_dropped", "n_docs", "source", "shard", "metrics",
            "embed_seconds", "batch_size", "scoring", "versions")  # not "execution": it names the computer
QUESTIONS = (
    ("hard_set_test_overlap", "Was the model trained on pages or questions of the hard set (ViDoRe V3 finance, REAL-MM-RAG "
                              "FinSlides)?"),
    ("vidore_v1_test_overlap", "Was the model trained on test pages or questions of ViDoRe V1?"),
    ("corruption_augmented_training", "Was the model trained on damaged pages (blur, noise, ...) to make it robust?"),
)


def status(folder: Path) -> list[str]:
    """What is finished, and what can be added."""
    bl = board()
    cells = read_rows(folder)
    levels = bl.part_levels(cells)
    lines = [""]
    for part, name in bl.PART_NAMES.items():
        have = sum(s in bl.PARTS[part] for s, _ in cells)
        lines.append(f"  {name}: " + (f"complete ({levels[part]})" if part in levels else
                                      f"not complete ({have} runs so far)" if have else "not run (optional)"
                                      if part != "hard" else "not run"))
    lines.append("  real scans and photos: " + ("complete" if real_block(folder) else "not run (optional)"))
    lines.append("")
    lines.append("Ready for the leaderboard: use  degradis submit  with the same --model." if "hard" in levels else
                 "The leaderboard needs the hard set:  degradis run --parts hard  with the same --model.")
    return lines


def real_block(folder: Path) -> str:
    found = sorted((folder / "real").glob("*/realcapture_*.toml"))
    return found[0].read_text(encoding="utf-8").strip() if found else ""


def rankings(folder: Path, model_id: str, with_lookalike: bool) -> tuple[dict, dict]:
    """(the contents of rankings.json, the three look-alike accuracies), from the score matrices of the run."""
    from docrobust.retrieval.matrices import load_score_matrix

    bl = board()
    out, accuracy = {"top10": {}}, {}
    for s in bl.HARD:
        out["top10"][s] = {}
        for c in bl.RANK_CONDS:
            m = load_score_matrix(folder / "matrices", model_id, s, condition(c))
            number = {d: i for i, d in enumerate(sorted(m.docids))}
            names, numbers = np.array(m.docids), np.array([number[d] for d in m.docids])
            # best first; equal scores are ordered by page name, last name first, as trec_eval does
            out["top10"][s][c] = [[int(x) for x in numbers[np.lexsort((names, row))[::-1][:10]]]
                                  for row in np.asarray(m.scores, dtype=np.float64)]
    if with_lookalike:
        key = json.loads(bl.ANSWER_KEY.read_text(encoding="utf-8"))["lookalike"]
        sys.path.insert(0, str(ROOT / "leaderboard"))
        from lookalike_accuracy import primary_queries

        asked = sorted(q for q, _, _ in primary_queries(CORPORA / bl.TC))
        out["lookalike"] = {}
        for c, name in bl.LOOKALIKE_KEYS.items():
            m = load_score_matrix(folder / "matrices", model_id, bl.TC, condition(c))
            column = {d: i for i, d in enumerate(m.docids)}
            in_order = np.array([column[d] for d in sorted(m.docids)])
            line = {q: i for i, q in enumerate(m.qids)}
            rows, hits = [], 0.0
            for q, (family, place) in zip(asked, key["answers"]):
                v = np.asarray(m.scores[line[q]], dtype=np.float64)[in_order[key["families"][family]]]
                ranks = [1 + int((v > x).sum()) for x in v]
                rows.append("".join(map(str, ranks)))
                hits += (ranks[place] == 1) / ranks.count(1)
            out["lookalike"][c], accuracy[name] = rows, round(hits / len(asked), 6)
    return out, accuracy


def model_page(model_id: str) -> dict:
    """What the model's page on Hugging Face says, as suggestions; empty if it is not there."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HFValidationError, HfHubHTTPError

    try:
        info = HfApi().model_info(model_id)
    except (HFValidationError, HfHubHTTPError, OSError):
        return {}
    card = info.card_data.to_dict() if info.card_data else {}
    licence = card.get("license_name") if card.get("license") == "other" else card.get("license")
    base = card.get("base_model")
    return {"url": f"https://huggingface.co/{model_id}", "license": licence or "",
            "parameters": f"{info.safetensors.total / 1e9:.2g}" if info.safetensors else "",
            "backbone": (base[0] if isinstance(base, list) else base or "").rpartition("/")[2]}


def size_in_mteb(about: dict) -> str:
    """Billions of parameters, as a suggestion. The page of a model saved as an add-on to another one does not say it."""
    if not about["loader"].startswith("MTEB"):
        return ""
    from docrobust.submission.loaders import _mteb

    try:
        n = _mteb().get_model_meta(about["model_id"], fetch_from_hf=False).n_parameters
    except (ImportError, KeyError):
        return ""
    return f"{n / 1e9:.3g}" if n else ""


def typed(question: str) -> str | None:
    """What the user types, or None if nobody can answer. Windows claims a terminal even where there is none."""
    try:
        return input(question).strip() if sys.stdin.isatty() else None
    except EOFError:
        return None


def is_number(text: str) -> bool:
    try:
        return float(text) > 0
    except ValueError:
        return False


def ask(args, saved: dict, key: str, question: str, suggestion: str = "", choices=(), fits=bool, needs="") -> str:
    """The value from the command line, else the user's answer; Enter takes the earlier answer or the suggestion."""
    fits = choices.__contains__ if choices else fits
    given, option = getattr(args, key, None), f"--{key.replace('_', '-')}"
    suggestion = saved.get(key) or suggestion
    if given is not None and not fits(given):
        raise SystemExit(f"{option}: {given!r} does not fit ({question}{needs})")
    while given is None:
        hint = (f" [{'/'.join(choices)}]" if choices else "") + (f" [Enter = {suggestion}]" if suggestion else "")
        answer = typed(f"{question}{hint} ")
        given = answer or suggestion
        if answer is None and not fits(given):
            raise SystemExit(f"missing: {option}  ({question})")
        if not fits(given):
            print("  " + (f"Please type one of: {', '.join(choices)}" if choices else needs or "Please type an answer."))
            given = None
    saved[key] = given
    return given


def form(args, folder: Path, about: dict, rows: dict, accuracy: dict, real: str) -> tuple[str, str]:
    """(folder name of the entry, text of submission.toml)."""
    path = folder / "answers.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    page = model_page(about["model_id"])
    a = lambda *x, **k: ask(args, saved, *x, **k)  # noqa: E731
    name = a("name", "Name on the leaderboard:", about["model_id"].rpartition("/")[2])
    backbone = a("backbone", "Model it was built from, with its size (e.g. Qwen2-VL-2B):", page.get("backbone", ""))
    parameters = a("parameters", "Parameters, in billions:", size_in_mteb(about) or page.get("parameters", ""),
                   fits=is_number, needs="Please type a number, for example 2.2")
    licence = a("license", "Licence of the model:", page.get("license", ""))
    url = a("url", "Where can the model be downloaded?", page.get("url", ""), fits=lambda v: v.startswith("https://"),
            needs="Please type an address that starts with https://")
    by = a("submitted_by", "Your name or team, as it should appear:")
    disclosure = {k: a(k, q, choices=("yes", "no", "unknown")) for k, q in QUESTIONS}
    damage = ""
    if disclosure["corruption_augmented_training"] == "yes":
        damage = a("corruption_training_details", "Which damage, and was it made with the Degradis code?")
    path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    row = next(iter(rows.values()))
    q = lambda v: json.dumps(v, ensure_ascii=False)  # noqa: E731  -- a JSON string is also a TOML string
    lines = [f"name = {q(name)}", f"model_id = {q(about['model_id'])}", f"revision = {q(about['revision'] or '')}",
             'kind = "visual"', f"vectors = {q('multi' if row['scoring'] == 'maxsim' else 'single')}",
             f"backbone = {q(backbone)}", f"parameters_billion = {float(parameters)}", f"license = {q(licence)}", f"url = {q(url)}",
             f"paper_url = {q(args.paper_url or '')}", f"submitted_by = {q(by)}",
             f"date = {max(r['ts'] for r in rows.values())[:10]}", f"grid = {q(board().entry_level(rows))}",
             'results = "results.jsonl"', 'verification = "self-reported"', f"loader = {q(about['loader'])}",
             f"notes = {q(args.notes or '')}", "", "[disclosure]", *(f"{k} = {q(v)}" for k, v in disclosure.items()),
             f"corruption_training_details = {q(damage)}"]
    if accuracy:
        lines += ["", "[lookalike]", *(f"{k} = {v}" for k, v in accuracy.items()), 'source = "degradis submit"']
    if real:
        lines += ["", real]
    slug = args.slug or re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-.")
    return slug, "\n".join(lines) + "\n"


def check(packed: Path, slug: str) -> tuple[bool, str]:
    """Run the leaderboard's own check on the entry, next to the present entries, in a temporary folder."""
    bl = board()
    real_place = bl.SUBMISSIONS
    with tempfile.TemporaryDirectory() as tmp:
        bl.SUBMISSIONS = Path(tmp) / "submissions"
        shutil.copytree(real_place, bl.SUBMISSIONS)
        try:
            summary = Path(tmp) / "summary.md"
            with contextlib.redirect_stdout(io.StringIO()):
                bl.main(["unpack", str(packed)])
                code = bl.main(["--about", slug, "--summary", str(summary), "--out", str(Path(tmp) / "board.json")])
            return code == 0, summary.read_text(encoding="utf-8")
        finally:
            bl.SUBMISSIONS = real_place


def gh(*args: str, data: dict | None = None) -> str:
    """Run GitHub's own command-line tool, which holds the user's login."""
    done = subprocess.run(["gh", *args], input=json.dumps(data) if data is not None else None, capture_output=True,
                          text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(f"GitHub refused: {done.stderr.strip()}\nUse the browser form instead:  --send form")
    return done.stdout.strip()


def send_pull_request(packed: Path, slug: str, report: str) -> str:
    """One commit on a branch of the user's own copy of the repository, and a pull request."""
    with tempfile.TemporaryDirectory() as tmp:
        bl = board()
        real_place, bl.SUBMISSIONS = bl.SUBMISSIONS, Path(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                bl.main(["unpack", str(packed)])
        finally:
            bl.SUBMISSIONS = real_place
        files = {f.name: f.read_bytes() for f in (Path(tmp) / slug).iterdir()}
    user = gh("api", "user", "--jq", ".login")
    if gh("api", f"repos/{REPO}", "--jq", ".permissions.push") == "true":  # a maintainer needs no copy
        copy = REPO
    else:
        gh("repo", "fork", REPO, "--clone=false")
        copy = gh("api", f"repos/{REPO}/forks?per_page=100", "--paginate", "--jq",
                  f'.[] | select(.owner.login == "{user}") | .full_name')
    base = gh("api", f"repos/{REPO}/commits/main", "--jq", ".sha")
    tree = [{"path": f"leaderboard/submissions/{slug}/{name}", "mode": "100644", "type": "blob", "sha": gh(
        "api", f"repos/{copy}/git/blobs", "--input", "-", "--jq", ".sha",
        data={"content": base64.b64encode(data).decode(), "encoding": "base64"})} for name, data in files.items()]
    new_tree = gh("api", f"repos/{copy}/git/trees", "--input", "-", "--jq", ".sha", data={"base_tree": base, "tree": tree})
    commit = gh("api", f"repos/{copy}/git/commits", "--input", "-", "--jq", ".sha",
                data={"message": f"Leaderboard: add {slug}", "tree": new_tree, "parents": [base]})
    gh("api", f"repos/{copy}/git/refs", "--input", "-", data={"ref": f"refs/heads/submit-{slug}", "sha": commit})
    return gh("pr", "create", "--repo", REPO, "--head", f"{copy.partition('/')[0]}:submit-{slug}", "--base", "main",
              "--title", f"Leaderboard: {slug}", "--body", f"{report}\nMade with `degradis submit` on the submitter's computer. "
              "The check below works the scores out again.")


def main(args) -> int:
    bl = board()
    folder = run_folder(args.model)
    rows = read_rows(folder)
    levels = bl.part_levels(rows)
    if "hard" not in levels:
        raise SystemExit("\n".join(status(folder)).strip())
    about = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    partial = [p for p in bl.PARTS if p not in levels and any(s in bl.PARTS[p] for s, _ in rows)]
    if partial:
        print("Left out because it is not complete: " + ", ".join(bl.PART_NAMES[p] for p in partial))
    rows = {k: r for k, r in rows.items() if not any(k[0] in bl.PARTS[p] for p in partial)}
    lists, accuracy = rankings(folder, about["model_id"], "lookalike" in levels)
    slug, text = form(args, folder, about, rows, accuracy, real_block(folder))
    tomllib.loads(text)
    code = folder / "model_code.py"
    entry = {"format": bl.PACK_FORMAT, "slug": slug, "form": text,
             "results": [{k: rows[c][k] for k in ROW_KEYS if k in rows[c]} for c in sorted(rows)],
             "rankings": {"model_id": about["model_id"], "revision": about["revision"] or "", **lists},
             "model_code": code.read_text(encoding="utf-8") if code.is_file() else ""}
    packed = folder / "submission.json"
    packed.write_text(json.dumps(entry, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
    good, report = check(packed, slug)
    print(f"\n{report}\nThe entry: {packed} ({packed.stat().st_size / 1e6:.1f} MB)")
    if not good:
        print("Nothing was sent.")
        return 1
    how = args.send or ("pull-request" if shutil.which("gh") and not subprocess.run(
        ["gh", "auth", "status"], capture_output=True).returncode else "form")
    if how == "none":
        return 0
    print("It will be public: the form above, the scores, the ten best pages per question" +
          (", and your Python file" if entry["model_code"] else "") + ". No data about your computer is in it except the "
          "versions of the software.")
    if not args.yes:
        if (typed("Send it to the leaderboard? [yes/no] ") or "").lower() not in ("y", "yes"):
            print("Nothing was sent.")
            return 0
    if how == "pull-request":
        print("Sent: " + send_pull_request(packed, slug, report))
    else:
        link = f"https://github.com/{REPO}/issues/new?template=submit-model.yml"
        print(f"Drop the file {packed.name} on the form in your browser and send it: {link}")
        webbrowser.open(link)
    return 0
