"""Command line of the real-capture check.

    python scripts/run_realcapture.py <command> [options]      (or: python -m docrobust.realcapture <command>)

Commands
  plan            files, bytes, free disk, items to embed, rough times and each source's terms (no network)
  fetch           print the terms, then download and verify the pinned upstream files (needs --accept-terms)
  verify-data     re-hash the fetched files, decode clean pages, rebuild captures and redacted texts
  verify-reference  recompute both reference.json files from scores.jsonl (exact; seconds)
  self-test       replay one system's shipped scores through the whole runner on the CPU (exact; needs torch)
  run             embed (pool and capture passes), then score, compare and print the [realcapture] block
  score / compare / toml   recompose and re-total a run on the CPU / print the comparison / print the block
  all             fetch, verify-data, run, compare and toml in one command

Common options: --data-dir (default <repo>/realcapture), --data-root (default data_cache/realcapture/upstream),
--work (default data_cache/realcapture/runs). Inside the repository, writes are allowed only under data_cache/.

Exit codes: 0 ok; 1 a check failed; 2 usage error or refused; 3 more work remains (--max-items); 4 a download failed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docrobust.realcapture import (COMPONENTS, PROTOCOL, REFERENCE_QUERY_SET, default_data_dir, default_data_root,
                                   default_verify_dir, default_work, repo_root)

OK, FAILED, REFUSED, MORE, DOWNLOAD_FAILED = 0, 1, 2, 3, 4
SETS = ("full", "smoke", "pixel-sample")


class Usage(Exception):
    """A usage error or a refused request (exit 2)."""


def _print(msg: str = "") -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- options
def _common(ap) -> None:
    ap.add_argument("--data-dir", default=None, help="the shipped data folder (default <repo>/realcapture)")
    ap.add_argument("--data-root", default=None, help="fetched upstream files (default data_cache/realcapture/upstream)")
    ap.add_argument("--work", default=None, help="run folders (default data_cache/realcapture/runs)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_realcapture.py", description="The real-capture check of Degradis.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan", help="what a fetch and a run need (no network)")
    _common(s)
    s.add_argument("--components", default="C1,C2")
    s.add_argument("--set", default="full", choices=SETS)
    s.add_argument("--model", action="append", default=[])
    for name in ("fetch", "all"):
        s = sub.add_parser(name, help="download the pinned upstream files" if name == "fetch"
                           else "fetch, verify-data, run, compare and toml")
        _common(s)
        s.add_argument("--accept-terms", action="store_true", help="I accept each source's terms (printed first)")
        s.add_argument("--components", default="C1,C2")
        s.add_argument("--set", default="full", choices=SETS if name == "fetch" else ("full", "smoke"))
        s.add_argument("--terms", action="store_true", help="also fetch the sources' licence and card files")
        s.add_argument("--workers", type=int, default=8)
        s.add_argument("--keep-parts", action="store_true", help="keep the PureDocBench archive parts")
        if name == "all":
            _run_args(s)
    s = sub.add_parser("verify-data", help="check the fetched files, pages, captures and texts")
    _common(s)
    s.add_argument("--components", default="C1,C2")
    s.add_argument("--set", default="full", choices=SETS)
    s.add_argument("--workers", type=int, default=1)
    s = sub.add_parser("verify-reference", help="recompute both reference.json files from scores.jsonl")
    _common(s)
    s = sub.add_parser("self-test", help="replay shipped scores through the whole runner (CPU)")
    _common(s)
    s.add_argument("--model", action="append", default=[], help="reference row (default: the first of each component)")
    s.add_argument("--components", default="C1,C2")
    s = sub.add_parser("run", help="embed, score, compare, print the block")
    _common(s)
    _run_args(s)
    s.add_argument("--components", default="C1,C2")
    s.add_argument("--set", default="full", choices=("full", "smoke"))
    for name in ("score", "compare", "toml"):
        s = sub.add_parser(name)
        _common(s)
        s.add_argument("--model", action="append", required=True)
        s.add_argument("--set", default="full", choices=("full", "smoke"))
        s.add_argument("--bootstrap", type=int, default=None)
    return ap


def _run_args(s) -> None:
    s.add_argument("--model", action="append", required=True, help="result row of the harness registry (repeatable)")
    s.add_argument("--wrapper-modules", nargs="*", default=[], help="extra wrapper modules with MODEL_SPECS")
    s.add_argument("--extra-path", action="append", default=[], help="folder added to sys.path for this command")
    s.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    s.add_argument("--page-batch", type=int, default=None)
    s.add_argument("--max-items", type=int, default=0, help="stop after this many items (exit 3: run again)")
    s.add_argument("--bootstrap", type=int, default=10000)
    s.add_argument("--allow-pixel-mismatch", action="store_true",
                   help="go on when a rebuilt image differs from its checksum (marks the run not pixel-exact)")


def _components(spec: str) -> list[str]:
    comps = [c.strip().upper() for c in spec.split(",") if c.strip()]
    bad = [c for c in comps if c not in COMPONENTS]
    if bad or not comps:
        raise Usage(f"--components must be a subset of {','.join(COMPONENTS)}, got {spec!r}")
    return comps


def _writable(path: Path, what: str) -> Path:
    """Inside the repository only data_cache/ may be written; paths outside it are allowed."""
    p = Path(os.path.abspath(path))
    root = Path(os.path.abspath(repo_root()))
    try:
        rel = p.relative_to(root)
    except ValueError:
        return p
    if not rel.parts or rel.parts[0] != "data_cache":
        raise Usage(f"{what} {p} is inside the repository but not under data_cache/; refused")
    return p


def _paths(a):
    data_dir = Path(a.data_dir) if a.data_dir else default_data_dir()
    data_root = _writable(Path(a.data_root) if a.data_root else default_data_root(), "--data-root")
    work = _writable(Path(a.work) if a.work else default_work(), "--work")
    return data_dir, data_root, work


def _track(data_dir, comps=COMPONENTS, load_scores=False):
    from docrobust.realcapture.artifacts import Track

    return Track(data_dir, components=comps, load_scores=load_scores)


# ----------------------------------------------------------------------------- file selection
def selected_files(component, set_name: str, terms: bool = False) -> list[dict]:
    rows = []
    for r in component.files.values():
        role = r["role"]
        if role == "terms":
            if terms:
                rows.append(r)
            continue
        if set_name == "full":
            rows.append(r)
        elif set_name == "smoke" and r.get("smoke"):
            rows.append(r)
        elif set_name == "pixel-sample" and r.get("pixel_sample"):
            rows.append(r)
    return sorted(rows, key=lambda r: r["key"])


def _terms_text(sources) -> list[str]:
    from docrobust.realcapture.fetcher import TERMS

    return [f"- {TERMS[s]}" for s in sources]


def _sources(rows) -> list[str]:
    order = ("omnidocbench", "real5", "puredocbench")
    have = {r["source"] for r in rows}
    return [s for s in order if s in have]


# ----------------------------------------------------------------------------- plan
def cmd_plan(a) -> int:
    from docrobust.realcapture.fetcher import content_path, file_ok, free_bytes

    data_dir, data_root, _ = _paths(a)
    comps = _components(a.components)
    track = _track(data_dir, comps)
    need_total = 0
    srcs = set()
    for c in comps:
        comp = track.components[c]
        rows = selected_files(comp, a.set)
        if not rows:
            _print(f"{c}: nothing in the {a.set} set")
            continue
        srcs |= set(_sources(rows))
        present = [r for r in rows if file_ok(content_path(data_root, r), r["sha256"], r["size"])]
        missing = [r for r in rows if r not in present]
        nbytes = sum(r["size"] for r in missing)
        members = [r for r in missing if "member" in r]
        if members:
            arch = track.pins["sources"]["puredocbench"]["archive"]
            nbytes_peak = nbytes + arch["bytes"]
            _print(f"{c}: {len(rows)} files, {sum(r['size'] for r in rows):,} B; {len(missing)} to fetch "
                   f"({nbytes:,} B kept; the {len(arch['parts'])} archive parts, {arch['bytes']:,} B, are downloaded "
                   f"and deleted after extraction: peak {nbytes_peak:,} B)")
            nbytes = nbytes_peak
        else:
            _print(f"{c}: {len(rows)} files, {sum(r['size'] for r in rows):,} B; {len(missing)} to fetch ({nbytes:,} B)")
        need_total += nbytes
        if a.set in ("full", "smoke"):
            pool = comp.pool if a.set == "full" else comp.smoke_pages()
            golds = set(comp.pool) if a.set == "full" else set(comp.smoke_gold_pages())
            gold = {q["gold_page"] for q in comp.queries if q["gold_page"] in golds}
            n_cap = sum(1 + len(comp.captures_of(p)) for p in gold if comp.captures_of(p))
            _print(f"    items to embed: pool {len(pool)}, capture {n_cap} (fresh + captures of {len(gold)} pages); "
                   f"queries {sum(1 for q in comp.queries if q['gold_page'] in gold)}")
    free = free_bytes(data_root)
    _print(f"free disk at {data_root}: {free:,} B; needed with 10 % margin: {int(need_total * 1.1):,} B")
    _print("Rough times for one model on a 24-48 GB GPU, C1 and C2 together: about 0.5 h (ColModernVBERT) to 2.25 h "
           "(DSE); C1 alone about two thirds of that. CPU-only embedding of real models takes days.")
    _print("Terms of the sources (fetch asks you to accept them):")
    for line in _terms_text(sorted(srcs, key=("omnidocbench", "real5", "puredocbench").index)):
        _print(line)
    return OK


# ----------------------------------------------------------------------------- fetch
def cmd_fetch(a, track=None) -> int:
    from docrobust.realcapture.fetcher import FetchError, Fetcher, content_path, file_ok, free_bytes

    data_dir, data_root, _ = _paths(a)
    comps = _components(a.components)
    track = track or _track(data_dir, comps)
    rows = []
    for c in comps:
        comp = track.components[c]
        sel = selected_files(comp, a.set, terms=a.terms)
        if a.set in ("full", "smoke") and sel:
            ann = comp.annotation_file()
            if ann not in sel:
                sel.append(ann)
        rows += sel
    srcs = _sources(rows)
    _print("Terms of the selected sources:")
    for line in _terms_text(srcs):
        _print(line)
    if not a.accept_terms:
        _print("refused: read the terms above, then pass --accept-terms")
        return REFUSED
    todo = [r for r in rows if not file_ok(content_path(data_root, r), r["sha256"], r["size"])]
    need = sum(r["size"] for r in todo)
    if any("member" in r for r in todo):
        need += track.pins["sources"]["puredocbench"]["archive"]["bytes"]
    data_root.mkdir(parents=True, exist_ok=True)
    free = free_bytes(data_root)
    if free < need * 1.1:
        _print(f"refused: {free:,} B free at {data_root}, {int(need * 1.1):,} B needed (10 % margin)")
        return REFUSED
    f = Fetcher(data_root, track.pins)
    plain = [r for r in todo if "path" in r]
    members = [r for r in todo if "member" in r]
    _print(f"fetching {len(plain)} files and {len(members)} archive members ({need:,} B) into {data_root}")
    try:
        with ThreadPoolExecutor(max_workers=max(1, int(a.workers))) as ex:
            for _ in ex.map(f.fetch_file, plain):
                pass
        if members:
            f.fetch_archive_members(members, keep_parts=a.keep_parts)
    except FetchError as exc:
        _print(f"download failed: {exc}")
        return DOWNLOAD_FAILED
    bad = [r["key"] for r in rows if not file_ok(content_path(data_root, r), r["sha256"], r["size"])]
    if bad:
        _print(f"download failed: {len(bad)} files do not verify, e.g. {bad[0]}")
        return DOWNLOAD_FAILED
    _print(f"fetch: {len(rows)} files verified ({f.downloaded_bytes:,} B downloaded)")
    return OK


# ----------------------------------------------------------------------------- verify-data
def _stratum(cap: dict, files: dict) -> str:
    prep, expect = cap["prep"], cap["expect"]
    sheet = "applied" if prep["sheet_crop"] is not None else ("not_applied" if cap["phone_frame"] else "none")
    ftype = Path(files[cap["file"]].get("path") or files[cap["file"]].get("member")).suffix.lower()
    return (f"{cap['condition']}|rot{prep['rot_k'] % 4}|{sheet}|box_{'null' if expect['aspect_box'] is None else 'set'}"
            f"|{expect['interp']}|{ftype}")


def _check_capture(args):
    cap, path = args
    from docrobust.realcapture.pixels import PixelError, rebuild_capture

    try:
        rebuild_capture(cap, path)
        return cap["capture_id"], None
    except PixelError as exc:
        return cap["capture_id"], f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 -- a decode failure is a check failure, never a crash
        return cap["capture_id"], f"{type(exc).__name__}: {exc}"


def cmd_verify_data(a) -> int:
    from docrobust.realcapture.artifacts import AnnotationSource, DataError, rebuild_texts
    from docrobust.realcapture.fetcher import content_path, file_ok
    from docrobust.realcapture.pixels import PixelError, clean_page, diagnostics

    data_dir, data_root, _ = _paths(a)
    out_dir = _writable(default_verify_dir() if a.work is None else Path(a.work).parent / "verify", "verify output")
    comps = _components(a.components)
    track = _track(data_dir, comps)
    ok_all = True
    for c in comps:
        comp = track.components[c]
        rows = selected_files(comp, a.set)
        if not rows:
            _print(f"{c}: nothing in the {a.set} set")
            continue
        keys = {r["key"] for r in rows}
        present = {r["key"] for r in rows if file_ok(content_path(data_root, r), r["sha256"], r["size"])}
        missing = sorted(keys - present)
        rep = {"component": c, "set": a.set, "files": len(rows), "files_ok": len(present), "files_missing": missing[:20],
               "n_files_missing": len(missing), "platform": diagnostics()}
        pages = [p for p in comp.pages if p["file"] in present]
        bad_pages = []
        for p in pages:
            try:
                clean_page(p, content_path(data_root, comp.files[p["file"]]))
            except (PixelError, OSError) as exc:
                bad_pages.append({"page_id": p["page_id"], "error": f"{type(exc).__name__}: {exc}"})
        caps = [cp for cp in comp.captures if cp["file"] in present]
        jobs = [(cp, content_path(data_root, comp.files[cp["file"]])) for cp in caps]
        if a.workers and a.workers > 1 and len(jobs) > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                res = list(ex.map(_check_capture, jobs))
        else:
            res = [_check_capture(j) for j in jobs]
        errors = {cid: err for cid, err in res if err}
        strata = defaultdict(lambda: [0, 0])
        for cp in caps:
            s = strata[_stratum(cp, comp.files)]
            s[0] += 1
            s[1] += cp["capture_id"] not in errors
        rep.update({"clean_pages_checked": len(pages), "clean_page_failures": bad_pages,
                    "captures_checked": len(caps), "capture_failures": [{"capture_id": k, "error": v}
                                                                        for k, v in sorted(errors.items())],
                    "strata": {k: {"captures": v[0], "pass": v[1]} for k, v in sorted(strata.items())}})
        ann_row = comp.annotation_file()
        ann_path = content_path(data_root, ann_row)
        if file_ok(ann_path, ann_row["sha256"], ann_row["size"]):
            try:
                texts = rebuild_texts(comp, AnnotationSource(comp, ann_path))
                rep["texts_rebuilt"] = sum(1 for q in comp.queries if q["text"] is None)
                rep["texts_ok"] = len(texts)
            except DataError as exc:
                rep["text_failure"] = str(exc)
        else:
            rep["texts_rebuilt"] = None
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{c.lower()}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
        ok = not missing and not bad_pages and not errors and "text_failure" not in rep
        ok_all &= ok
        _print(f"{c}: files {len(present)}/{len(rows)}; clean pages {len(pages) - len(bad_pages)}/{len(pages)}; "
               f"captures {len(caps) - len(errors)}/{len(caps)} pixel-exact; redacted texts rebuilt "
               f"{rep.get('texts_rebuilt')}; {'PASS' if ok else 'FAIL'} -> {out_dir / (c.lower() + '.json')}")
        if a.set == "pixel-sample" or errors:
            for k, v in sorted(rep["strata"].items()):
                _print(f"    {k}: {v['pass']}/{v['captures']}")
        for e in list(errors.items())[:5]:
            _print(f"    mismatch {e[0]}: {e[1]}")
    return OK if ok_all else FAILED


# ----------------------------------------------------------------------------- verify-reference and self-test
def cmd_verify_reference(a) -> int:
    from docrobust.realcapture.report import verify_reference

    data_dir, _, _ = _paths(a)
    track = _track(data_dir, load_scores=True)
    ok, problems, counts = verify_reference(track)
    for p in problems[:20]:
        _print(f"  MISMATCH {p}")
    _print(f"verify-reference: {sum(counts.values())} values compared ({', '.join(f'{k} {v}' for k, v in counts.items())}); "
           f"{len(problems)} differences; {'PASS' if ok else 'FAIL'}")
    return OK if ok else FAILED


def run_self_test(track, rows_by_comp: dict, work: Path, log=_print, B: int = 200) -> tuple[bool, list[str], dict]:
    """Replay each chosen reference system through the runner (CPU) and compare with reference.json exactly."""
    from docrobust.realcapture import aggregate as A
    from docrobust.realcapture import encoder as E
    from docrobust.realcapture.replay import ReplayItemSource, ReplayRetriever
    from docrobust.realcapture.report import RESULT_FIELDS, score_component

    problems, counts = [], {}
    for c, row in rows_by_comp.items():
        comp = track.components[c]
        ref = {s["row"]: s for s in comp.reference["systems"]}[row]
        rows = comp.scores()[row]
        qids = [q["qid"] for q in comp.queries]
        gold = [comp.page_of_query(q) for q in qids]
        groups = E.capture_groups(comp, gold)
        pool_ids = E.pool_items(comp.pool)
        src = ReplayItemSource(pool_ids + [i for g in groups for i in g])
        ret = ReplayRetriever(row, rows, gold, comp.pool, src, model_id=ref["model_id"])
        pb = ref["runs"][-1]["page_batch"] if ref.get("runs") else 8
        ci = max(8, pb)
        out = Path(work) / f"selftest__{row}" / c
        if out.exists():
            shutil.rmtree(out)
        emb = E.Embedder(out, comp, {row: ret}, {}, src, "cpu", pb, ci, track.data_version, "self-test", log=log)
        q_embs = emb.queries(qids, qids)
        from docrobust.realcapture.artifacts import payload_sha256

        psha = payload_sha256(qids, qids)
        pool_chunks = E.chunk_list(pool_ids, ci)
        cap_chunks = E.chunk_groups(groups, ci)
        half = max(1, (len(pool_ids) + sum(len(g) for g in groups)) // 2)
        budget = [0]
        emb.run_pass("pool", pool_chunks, q_embs, psha, budget, half)       # stops part-way: exercises resume
        emb.run_pass("capture", cap_chunks, q_embs, psha, budget, half)
        budget = [0]
        done = emb.run_pass("pool", pool_chunks, q_embs, psha, budget, 0)
        done &= emb.run_pass("capture", cap_chunks, q_embs, psha, budget, 0)
        if not done:
            problems.append(f"{c}/{row}: the replay run did not complete")
            continue
        info = {"device": "cpu", "page_batch": pb, "query_batch": 16, "chunk_items": ci}
        res, _ = score_component(out, comp, [row], comp.pool, qids, src.expected_checksum, B, A.neutral_label, info)
        got = res[row]["query_sets"][REFERENCE_QUERY_SET]
        n = 0
        for cond in comp.conditions:
            for k in RESULT_FIELDS:
                n += 1
                if got["per_condition"][cond][k] != ref["per_condition"][cond][k]:
                    problems.append(f"{c}/{row}/{cond}/{k}: {got['per_condition'][cond][k]!r} != "
                                    f"{ref['per_condition'][cond][k]!r}")
        n += 1
        if got["mean_R"] != ref["mean_R"]:
            problems.append(f"{c}/{row}/mean_R: {got['mean_R']!r} != {ref['mean_R']!r}")
        if not res[row]["complete"] or not res[row]["pixel_exact"]:
            problems.append(f"{c}/{row}: replay run not complete or not pixel-exact")
        counts[f"{c}/{row}"] = n
        log(f"self-test {c}/{row}: {n} values compared, {sum(1 for p in problems if p.startswith(c + '/' + row))} "
            "differences")
    return not problems, problems, counts


def cmd_self_test(a) -> int:
    data_dir, _, work = _paths(a)
    comps = _components(a.components)
    track = _track(data_dir, comps, load_scores=True)
    chosen = {}
    for c in comps:
        rows = [s["row"] for s in track.components[c].reference["systems"]]
        pick = [m for m in a.model if m in rows]
        chosen[c] = pick[0] if pick else rows[0]
    ok, problems, counts = run_self_test(track, chosen, work)
    for p in problems[:20]:
        _print(f"  MISMATCH {p}")
    _print(f"self-test: {sum(counts.values())} values compared over {', '.join(counts)}; {len(problems)} differences; "
           f"{'PASS' if ok else 'FAIL'}")
    return OK if ok else FAILED


# ----------------------------------------------------------------------------- run, score, compare, toml
def run_slug(rows: list[str], set_name: str) -> str:
    slug = "+".join(re.sub(r"[^A-Za-z0-9._-]+", "_", r) for r in sorted(rows))
    return slug + ("__smoke" if set_name == "smoke" else "")


def _payload(comp, set_name: str) -> tuple[list[str], list[str]]:
    """(pool pages, payload qids) of a run."""
    if set_name == "smoke":
        pool = comp.smoke_pages()
        if not pool:
            return [], []
        gold = set(comp.smoke_gold_pages())
        qids = [q["qid"] for q in comp.queries if q["gold_page"] in gold]
        return pool, qids
    return list(comp.pool), [q["qid"] for q in comp.queries]


def _default_page_batch(rows, specs, track) -> int:
    for r in rows:
        for c in COMPONENTS:
            ref = (track.components.get(c).reference or {}) if c in track.components else {}
            for s in ref.get("systems", []):
                if s["row"] == r and s.get("runs"):
                    pool_runs = [x for x in s["runs"] if x["pass"] == "pool"] or s["runs"]
                    return int(pool_runs[-1]["page_batch"])
    return int(specs[rows[0]].get("batch_default", 4))


def cmd_run(a, track=None) -> int:
    from docrobust.realcapture import aggregate as A
    from docrobust.realcapture import encoder as E
    from docrobust.realcapture.artifacts import AnnotationSource, rebuild_texts, runner_hash
    from docrobust.realcapture.fetcher import content_path, file_ok
    from docrobust.realcapture.pixels import PixelError, PixelItemSource

    data_dir, data_root, work = _paths(a)
    comps = _components(a.components)
    if a.set == "smoke":
        comps = [c for c in comps if c == "C1"]
    track = track or _track(data_dir, comps, load_scores=True)
    rows = list(dict.fromkeys(a.model))
    added = []
    for d in a.extra_path:
        p = str(Path(d).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
            added.append(p)
    try:
        specs = E.load_specs(a.wrapper_modules)
        for r in rows:
            if r not in specs:
                raise Usage(f"unknown model row {r!r}")
        device = E.resolve_device(a.device, _print)
        page_batch = a.page_batch or _default_page_batch(rows, specs, track)
        chunk_items = max(8, page_batch)
        rets = E.load_retrievers(rows, specs, device)
        commit = E.code_commit()
        runner = runner_hash()
        if runner not in track.manifest.get("accepted_runner_hashes", []):
            _print(f"NOTE: runner hash {runner} is not in accepted_runner_hashes (modified code?); a submission "
                   "block from this run will not be accepted")
        run_dir = work / run_slug(rows, a.set)
        run_dir.mkdir(parents=True, exist_ok=True)
        info_p = run_dir / "run.json"
        run_info = {"protocol": PROTOCOL, "rows": sorted(rows), "set": a.set, "components": comps,
                    "data_version": track.data_version, "device": device, "page_batch": page_batch,
                    "query_batch": 16, "chunk_items": chunk_items, "wrapper_modules": list(a.wrapper_modules),
                    "bootstrap": a.bootstrap, "allow_pixel_mismatch": bool(a.allow_pixel_mismatch)}
        if info_p.is_file():
            old = json.loads(info_p.read_text(encoding="utf-8"))
            for k in ("rows", "set", "data_version", "device", "page_batch", "query_batch", "chunk_items"):
                if old.get(k) != run_info[k]:
                    raise E.RunRefused(f"{run_dir}: resume refused, {k} {old.get(k)!r} != {run_info[k]!r}")
        E.write_json(info_p, run_info)
        budget = [0]
        complete = True
        sources = {}
        for c in comps:
            comp = track.components[c]
            pool, qids = _payload(comp, a.set)
            if not qids:
                _print(f"{c}: nothing to run in the {a.set} set")
                continue
            need_ann = any(comp.query(q)["text"] is None for q in qids)
            ann = None
            if need_ann:
                ann_row = comp.annotation_file()
                ann_path = content_path(data_root, ann_row)
                if not file_ok(ann_path, ann_row["sha256"], ann_row["size"]):
                    raise Usage(f"{c}: the annotation file {ann_row['path']} is needed to rebuild redacted texts; run "
                                "fetch first")
                ann = AnnotationSource(comp, ann_path)
            texts_all = rebuild_texts(comp, ann) if ann is not None else {q["qid"]: q["text"] for q in comp.queries
                                                                         if q["text"] is not None}
            texts = [texts_all[q] for q in qids]
            src = PixelItemSource(comp, data_root, allow_mismatch=a.allow_pixel_mismatch)
            sources[c] = src
            emb = E.Embedder(run_dir / c, comp, rets, specs, src, device, page_batch, chunk_items, track.data_version,
                             commit, log=_print)
            from docrobust.realcapture.artifacts import payload_sha256

            psha = payload_sha256(qids, texts)
            q_embs = emb.queries(qids, texts)
            gold = [comp.page_of_query(q) for q in qids]
            done = emb.run_pass("pool", E.chunk_list(E.pool_items(pool), chunk_items), q_embs, psha, budget, a.max_items)
            done &= emb.run_pass("capture", E.chunk_groups(E.capture_groups(comp, gold), chunk_items), q_embs, psha,
                                 budget, a.max_items)
            complete &= done
            _print(f"{c}: passes {'complete' if done else 'not complete yet'} ({budget[0]} items embedded so far)")
        if not complete:
            _print("more work remains: run the same command again (exit 3)")
            return MORE
        return _score_and_report(a, track, rows, comps, run_dir, run_info, commit, runner,
                                 {c: s.mismatches for c, s in sources.items()})
    except PixelError as exc:
        _print(f"pixel check failed: {exc} (see verify-data; --allow-pixel-mismatch marks the run not pixel-exact)")
        return FAILED
    finally:
        for p in added:
            if p in sys.path:
                sys.path.remove(p)


def _score_and_report(a, track, rows, comps, run_dir: Path, run_info: dict, commit: str, runner: str,
                      mismatches: dict | None = None) -> int:
    from docrobust.realcapture import aggregate as A
    from docrobust.realcapture.report import comparison, per_query_rows, score_component, write_outputs

    B = int(getattr(a, "bootstrap", None) or run_info.get("bootstrap") or 10000)
    results = {"protocol": PROTOCOL, "data_version": track.data_version, "runner": runner, "code_commit": commit,
               "set": run_info["set"], "smoke": run_info["set"] != "full", "bootstrap": B,
               "label": A.neutral_label("<component>", "<query set>"), "rows": {}}
    comparisons, per_query, composed_all = {}, {}, {}
    for r in rows:
        results["rows"][r] = {"components": {}}
    for c in comps:
        comp = track.components[c]
        pool, qids = _payload(comp, run_info["set"])
        cdir = run_dir / c
        if not qids or not (cdir / "pool").is_dir():
            continue
        meta = json.loads((cdir / "pool" / "meta.json").read_text(encoding="utf-8"))
        s0 = meta["sessions"][0]
        info = {"device": s0["device"], "maxsim_dtype": s0["maxsim_dtype"], "page_batch": s0["page_batch"],
                "query_batch": s0["query_batch"], "chunk_items": s0["chunk_items"],
                "payload_sha256": meta["payload_sha256"], "n_payload": len(qids),
                "data_version": track.data_version, "runner": runner, "code_commit": commit,
                "smoke": run_info["set"] != "full"}
        res, composed = score_component(cdir, comp, rows, pool, qids, comp.expected_checksum, B, A.neutral_label, info)
        if mismatches and mismatches.get(c):
            for r in rows:
                res[r]["pixel_exact"] = False
                res[r]["pixel_mismatches"] = max(res[r]["pixel_mismatches"], len(mismatches[c]))
        for r in rows:
            results["rows"][r]["components"][c] = res[r]
            results["rows"][r]["model_id"] = s0["model_ids"].get(r)
            results["rows"][r]["model_revision"] = s0["revisions"].get(r)
            results["rows"][r]["scoring"] = meta["sessions"][0].get("scoring", {}).get(r)
            if run_info["set"] == "full" and comp.reference is not None:
                comparisons.setdefault(r, {})[c] = comparison(comp, res[r], B, A.neutral_label)
        per_query[c] = per_query_rows(comp, composed)
        composed_all[c] = composed
    blocks = write_outputs(run_dir, results, comparisons, per_query, composed_all)
    _print_comparison(results, comparisons)
    for r, (block, why) in blocks.items():
        if block:
            _print(f"\n[realcapture] block for {r} (also in {run_dir / ('realcapture_' + r + '.toml')}):\n")
            _print(block)
        else:
            _print(f"no [realcapture] block for {r}: {why}")
    _print(f"outputs: {run_dir}")
    ok = all(cr.get("complete") for rr in results["rows"].values() for cr in rr["components"].values())
    return OK if ok else FAILED


def _print_comparison(results: dict, comparisons: dict) -> None:
    for r, rr in results["rows"].items():
        for c, cr in rr["components"].items():
            prim = cr["query_sets"].get(REFERENCE_QUERY_SET, {})
            cmp_ = comparisons.get(r, {}).get(c)
            _print(f"{r} / {c}: complete {cr['complete']}, pixel exact {cr['pixel_exact']}, mean R "
                   f"{prim.get('mean_R')}")
            for cond, v in prim.get("per_condition", {}).items():
                extra = ""
                if cmp_:
                    cc = cmp_["conditions"][cond]
                    extra = f"; place {cc['place_among_12']} of 13; ten-system mean {cc['fleet_mean_R']}"
                ci = v["R_ci95"]
                _print(f"    {cond}: R {v['R']:.6f} [{ci[0]:.4f}, {ci[1]:.4f}] on {v['n_queries']} queries{extra}")


def _load_run(a):
    data_dir, _, work = _paths(a)
    rows = list(dict.fromkeys(a.model))
    run_dir = work / run_slug(rows, a.set)
    if not (run_dir / "run.json").is_file():
        raise Usage(f"no run folder {run_dir} (run first)")
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    track = _track(data_dir, info["components"], load_scores=True)
    return track, rows, run_dir, info


def cmd_score(a) -> int:
    from docrobust.realcapture.artifacts import runner_hash
    from docrobust.realcapture.encoder import code_commit

    track, rows, run_dir, info = _load_run(a)
    if a.bootstrap:
        info["bootstrap"] = a.bootstrap
    return _score_and_report(a, track, rows, info["components"], run_dir, info, code_commit(), runner_hash())


def cmd_compare(a) -> int:
    _, rows, run_dir, _ = _load_run(a)
    p = run_dir / "report.md"
    if not p.is_file():
        raise Usage(f"{p} missing (run score first)")
    _print(p.read_text(encoding="utf-8"))
    return OK


def cmd_toml(a) -> int:
    _, rows, run_dir, _ = _load_run(a)
    code = OK
    for r in rows:
        p = run_dir / f"realcapture_{r}.toml"
        if p.is_file():
            _print(p.read_text(encoding="utf-8"))
        else:
            _print(f"no block for {r} (smoke, incomplete or not pixel-exact run; see results.json)")
            code = FAILED
    return code


def cmd_all(a) -> int:
    rc = cmd_fetch(a)
    if rc != OK:
        return rc
    va = argparse.Namespace(**{**vars(a), "workers": min(4, a.workers)})
    rc = cmd_verify_data(va)
    if rc != OK and not a.allow_pixel_mismatch:
        return rc
    return cmd_run(a)


COMMANDS = {"plan": cmd_plan, "fetch": cmd_fetch, "verify-data": cmd_verify_data,
            "verify-reference": cmd_verify_reference, "self-test": cmd_self_test, "run": cmd_run,
            "score": cmd_score, "compare": cmd_compare, "toml": cmd_toml, "all": cmd_all}


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass
    ap = build_parser()
    try:
        a = ap.parse_args(argv)
    except SystemExit as exc:
        return REFUSED if exc.code else OK
    from docrobust.realcapture.artifacts import DataError
    from docrobust.realcapture.encoder import RunFailed, RunRefused

    if a.cmd in ("run", "all") and "torch" not in sys.modules:
        # import-order guard (docrobust/retrieval/ocr_baselines.py): the wrapper modules load the augraphy/cv2 stack,
        # which must come before torch on Windows
        import docrobust.corruptions  # noqa: F401
    try:
        return COMMANDS[a.cmd](a)
    except Usage as exc:
        _print(f"refused: {exc}")
        return REFUSED
    except RunRefused as exc:
        _print(f"refused: {exc}")
        return REFUSED
    except (DataError, RunFailed) as exc:
        _print(f"FAILED: {exc}")
        return FAILED
