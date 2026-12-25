"""Scoring and outputs of the real-capture check: composition, totals, results.json, the per-query file, report.md,
the comparison with the 12 reference systems and the [realcapture] TOML block; plus verify-reference.

Output folder of a run (under data_cache/ by default): run.json; per component queries.json, queries.pt and
{pool,capture}/chunk_*.npz with meta.json and timing.jsonl; composed_<comp>.npz; per_query_<comp>.jsonl;
results.json; report.md; realcapture_<row>.toml. Nothing is ever written under results/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from docrobust.realcapture import MEAN_CONDITIONS, PROTOCOL, REFERENCE_QUERY_SET, REPORTED_ONLY
from docrobust.realcapture import aggregate as A
from docrobust.realcapture import swap
from docrobust.realcapture.encoder import read_pass, write_json

ALT_SET = "alt_judge"
RESULT_FIELDS = ("R", "R_direct", "n_pages", "n_queries", "clean_mean_ndcg5")


def _finite(o):
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ----------------------------------------------------------------------------- the reference systems
def reference_arrays(component, row: str, qids: list[str]) -> dict:
    """Compose one reference system from scores.jsonl on the given qids (a subset of the released queries)."""
    rows = component.scores()[row]
    pos = {r["qid"]: r for r in rows}
    sel = [pos[q] for q in qids]
    gold = [component.page_of_query(q) for q in qids]
    return swap.compose_from_scores(sel, gold, component.pool, component.conditions)


def reference_values(component, query_set: str = REFERENCE_QUERY_SET, W=None, exp=None) -> dict:
    """Every system's per-condition values, mean R and the fleet means, recomputed from scores.jsonl."""
    qids = [q["qid"] for q in component.queries]
    in_q = np.array([query_set in q["sets"] for q in component.queries], dtype=bool)
    exp = exp or A.expected_sets(component.name, component.queries, component.captures, query_set,
                                 component.conditions)
    systems = {}
    for row in component.scores():
        arrs = reference_arrays(component, row, qids)
        st = A.condition_stats(arrs, in_q, exp, component.conditions, W)
        systems[row] = {"per_condition": st["per_condition"],
                        "mean_R": A.mean_r(st["per_condition"], MEAN_CONDITIONS[component.name]),
                        "complete": st["complete"]}
    return {"systems": systems, "expected": exp}


def verify_reference(track) -> tuple[bool, list[str], dict]:
    """Recompute every value of both reference.json files from scores.jsonl; exact equality required."""
    problems: list[str] = []
    counts = {}
    for name, comp in track.components.items():
        ref = comp.reference
        if ref is None:
            problems.append(f"{name}: reference.json missing")
            continue
        if ref.get("data_version") != track.data_version:
            problems.append(f"{name}: reference.json data_version {ref.get('data_version')} != {track.data_version}")
        got = reference_values(comp, ref.get("query_set", REFERENCE_QUERY_SET))
        n = 0
        by_row = {s["row"]: s for s in ref["systems"]}
        if set(by_row) != set(got["systems"]):
            problems.append(f"{name}: reference systems {sorted(by_row)} != scores rows {sorted(got['systems'])}")
        for row, s in by_row.items():
            g = got["systems"].get(row)
            if g is None:
                continue
            for c in ref["conditions"]:
                for k in RESULT_FIELDS:
                    n += 1
                    if g["per_condition"][c][k] != s["per_condition"][c][k]:
                        problems.append(f"{name}/{row}/{c}/{k}: {g['per_condition'][c][k]!r} != "
                                        f"{s['per_condition'][c][k]!r}")
            n += 1
            if g["mean_R"] != s["mean_R"]:
                problems.append(f"{name}/{row}/mean_R: {g['mean_R']!r} != {s['mean_R']!r}")
        mid_row = {s["model_id"]: s["row"] for s in ref["systems"]}
        fleet_rows = [mid_row[m] for m in ref["fleet_mean"]["model_ids"]]
        fm = A.fleet_means(got["systems"], fleet_rows, ref["conditions"], ref["mean_conditions"])
        for c in ref["conditions"]:
            for k in ("R", "R_direct"):
                n += 1
                if fm["per_condition"][c][k] != ref["fleet_mean"]["per_condition"][c][k]:
                    problems.append(f"{name}/fleet/{c}/{k}: {fm['per_condition'][c][k]!r} != "
                                    f"{ref['fleet_mean']['per_condition'][c][k]!r}")
        n += 1
        if fm["mean_R"] != ref["fleet_mean"]["mean_R"]:
            problems.append(f"{name}/fleet/mean_R: {fm['mean_R']!r} != {ref['fleet_mean']['mean_R']!r}")
        counts[name] = n
    return not problems, problems, counts


# ----------------------------------------------------------------------------- scoring a run
def compose_run_row(comp_dir: Path, component, row: str, pool: list[str], qids: list[str], passes=None) -> tuple:
    """(S, composed arrays, pool checksums, capture checksums) of one system from its stored chunks."""
    passes = passes or {}
    if "pool" not in passes:
        passes["pool"] = read_pass(comp_dir / "pool", [row])
        passes["capture"] = read_pass(comp_dir / "capture", [row])
    pids, pcks, pblocks = passes["pool"]
    cids, ccks, cblocks = passes["capture"]
    col = {iid: i for i, iid in enumerate(pids)}
    missing = [p for p in pool if f"pool|{p}" not in col]
    if missing:
        raise RuntimeError(f"{component.name}: pool pass incomplete ({len(missing)} pages missing)")
    S32 = np.stack([pblocks[row][col[f"pool|{p}"]] for p in pool], axis=1).astype(np.float32)
    S = swap.cast16_checked(S32, "pool")
    gold = [component.page_of_query(q) for q in qids]
    cblock = cblocks[row] if cblocks[row] is not None else np.zeros((0, len(qids)), dtype=np.float32)
    arrays = swap.compose_component(S, qids, gold, pool, cids, cblock, component.conditions)
    return S, arrays, dict(zip(pids, pcks)), dict(zip(cids, ccks))


def drift_stats(arrays: dict) -> dict:
    d = arrays["drift_fresh_minus_stored"]
    ok = np.isfinite(d)
    if not ok.any():
        return {"mean": None, "sd": None, "max_abs": None}
    return {"mean": float(np.mean(d[ok])), "sd": float(np.std(d[ok])), "max_abs": float(np.max(np.abs(d[ok])))}


def control_r(arrays: dict) -> float | None:
    control = arrays["control_direct"]
    cl = arrays["clean_nd"][arrays["aff_idx"]]
    ok = np.isfinite(control)
    return float(control[ok].sum() / cl[ok].sum()) if ok.any() and cl[ok].sum() > 0 else None


def score_component(comp_dir: Path, component, rows: list[str], pool: list[str], qids: list[str], expected_checksum,
                    B: int, label_of, run_info: dict) -> tuple[dict, dict]:
    """Per-row results of one component, and the composed arrays (for composed_<comp>.npz and per_query)."""
    results, composed = {}, {}
    pdata = {"pool": read_pass(comp_dir / "pool", rows), "capture": read_pass(comp_dir / "capture", rows)}
    sets = {REFERENCE_QUERY_SET: B, ALT_SET: max(B // 5, 200)}
    for row in rows:
        one = {k: (v[0], v[1], {row: v[2][row]}) for k, v in pdata.items()}
        S, arrays, pck, cck = compose_run_row(comp_dir, component, row, pool, qids, one)
        gold_map = {q: component.page_of_query(q) for q in qids}
        code_path = swap.code_path_check(S, qids, pool, gold_map, arrays["clean_nd"])
        mismatches = [iid for iid, ck in {**pck, **cck}.items() if expected_checksum(iid) != ck]
        out = {**run_info, "code_path_max_abs_diff": code_path, "pixel_mismatches": len(mismatches),
               "pixel_exact": not mismatches and not run_info.get("pixel_mismatch_allowed_hits"),
               "control_R": control_r(arrays), "drift_fresh_minus_stored": drift_stats(arrays), "query_sets": {}}
        complete = True
        for qset, b in sets.items():
            in_q = np.array([qset in component.query_sets_of(q) for q in qids], dtype=bool)
            exp = A.expected_sets(component.name, [component.query(q) for q in qids], component.captures, qset,
                                  component.conditions)
            if not exp.pages:
                continue
            W = A.strat_counts(exp.strata, b, label_of(component.name, qset))
            st = A.condition_stats(arrays, in_q, exp, component.conditions, W)
            st["mean_R"] = A.mean_r(st["per_condition"], MEAN_CONDITIONS[component.name])
            st["bootstrap"] = b
            st["label"] = label_of(component.name, qset)
            out["query_sets"][qset] = st
            if qset == REFERENCE_QUERY_SET:
                complete = st["complete"]
        out["complete"] = bool(complete and code_path <= 1e-9)
        results[row] = out
        composed[row] = arrays
    return results, composed


def per_query_rows(component, composed: dict) -> list[dict]:
    out = []
    for row, arrs in sorted(composed.items()):
        aff = arrs["aff_idx"]
        pos = {int(i): k for k, i in enumerate(aff)}
        for i, q in enumerate(arrs["qids"].tolist()):
            k = pos.get(i)
            rec = {"row": row, "qid": q, "sets": sorted(component.query_sets_of(q)), "gold_page": str(arrs["gold"][i]),
                   "clean_nd": float(arrs["clean_nd"][i]),
                   "control": None if k is None else _finite(float(arrs["control_direct"][k])),
                   "paired": {c: None if k is None else _finite(float(arrs[f"paired__{c}"][k]))
                              for c in component.conditions},
                   "direct": {c: None if k is None else _finite(float(arrs[f"direct__{c}"][k]))
                              for c in component.conditions}}
            out.append(rec)
    return out


def write_composed(path: Path, composed: dict) -> None:
    import io
    import os

    arrays = {f"{row}__{k}": v for row, d in sorted(composed.items()) for k, v in d.items()}
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    import os

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes("".join(json.dumps(_finite(r), ensure_ascii=False, allow_nan=False) + "\n"
                            for r in rows).encode("utf-8"))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- comparison, report, TOML
def comparison(component, result: dict, B: int, label_of) -> dict:
    """The new system next to the 12 reference systems (recomputed from scores.jsonl with the same draw)."""
    qset = REFERENCE_QUERY_SET
    exp = A.expected_sets(component.name, component.queries, component.captures, qset, component.conditions)
    W = A.strat_counts(exp.strata, B, label_of(component.name, qset))
    ref = reference_values(component, qset, W, exp)
    ref_json = component.reference or {}
    names = {s["row"]: s.get("model_id", s["row"]) for s in ref_json.get("systems", [])}
    fleet = ref_json.get("fleet_mean", {})
    out = {"conditions": {}, "mean": {}}
    new = result["query_sets"].get(qset, {})
    for c in component.conditions:
        rows = [{"row": r, "model_id": names.get(r, r), "R": v["per_condition"][c]["R"],
                 "R_ci95": v["per_condition"][c]["R_ci95"]} for r, v in ref["systems"].items()]
        rows.sort(key=lambda x: -x["R"])
        mine = new.get("per_condition", {}).get(c, {})
        place = 1 + sum(1 for x in rows if mine.get("R") is not None and x["R"] > mine["R"])
        out["conditions"][c] = {"new": mine, "reference": rows, "place_among_12": place if mine else None,
                                "fleet_mean_R": fleet.get("per_condition", {}).get(c, {}).get("R")}
    rows = sorted(({"row": r, "model_id": names.get(r, r), "mean_R": v["mean_R"]} for r, v in ref["systems"].items()),
                  key=lambda x: -x["mean_R"])
    m = new.get("mean_R")
    out["mean"] = {"new": m, "reference": rows, "fleet_mean_R": fleet.get("mean_R"),
                   "place_among_12": (1 + sum(1 for x in rows if x["mean_R"] > m)) if m is not None else None}
    return out


def _f(x, nd: int = 4) -> str:
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(ci, nd: int = 4) -> str:
    return "" if not ci or ci[0] is None or not math.isfinite(ci[0]) else f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def render_report(results: dict, comparisons: dict) -> str:
    L = [f"# Real-capture check: {', '.join(results['rows'])}", "",
         f"Protocol `{PROTOCOL}`; data version `{results['data_version']}`; runner `{results['runner']}`; code commit "
         f"`{results['code_commit']}`; set `{results['set']}`; bootstrap B = {results['bootstrap']} "
         f"(label `{results['label']}`).", ""]
    if results["set"] != "full":
        L += ["This is a smoke run on a small subset: its numbers are not comparable with the reference systems.", ""]
    L += ["R is the share of clean nDCG@5 kept when only each query's answering page is replaced by its capture "
          "(paired mode, primary queries). The reference systems are recomputed from the shipped scores with the same "
          "bootstrap draw. Batch makeup differs from the original runs (718 or 648 queries instead of all generated "
          "queries, no gray items, whole page groups per chunk), so a re-run of a reference system can differ "
          "slightly even on the same GPU.", ""]
    for row, r in results["rows"].items():
        L += [f"## {row} ({r.get('model_id')})", ""]
        for comp, cr in r["components"].items():
            L += [f"### {comp}", "",
                  f"Device {cr.get('device')} (MaxSim {cr.get('maxsim_dtype')}); page batch {cr.get('page_batch')}; "
                  f"query batch {cr.get('query_batch')}; chunk items {cr.get('chunk_items')}; complete "
                  f"{cr.get('complete')}; pixel exact {cr.get('pixel_exact')} ({cr.get('pixel_mismatches')} "
                  f"mismatches); code-path difference {cr.get('code_path_max_abs_diff')}; control R "
                  f"{_f(cr.get('control_R'), 6)}.", ""]
            prim = cr["query_sets"].get(REFERENCE_QUERY_SET, {})
            cmp_ = (comparisons.get(row) or {}).get(comp)
            L += ["| condition | R [95% CI] | R direct | pages | queries | clean nDCG@5 | place among the 12 | "
                  "ten-system mean |", "|---|---|---|---|---|---|---|---|"]
            for c, v in prim.get("per_condition", {}).items():
                tag = " (reported, not averaged)" if c in REPORTED_ONLY[comp] else ""
                cc = (cmp_ or {}).get("conditions", {}).get(c, {})
                L.append(f"| {c}{tag} | {_f(v['R'])}{_ci(v['R_ci95'])} | {_f(v['R_direct'])} | {v['n_pages']} | "
                         f"{v['n_queries']} | {_f(v['clean_mean_ndcg5'])} | {cc.get('place_among_12', '')} | "
                         f"{_f(cc.get('fleet_mean_R'))} |")
            L += ["", f"Mean R: {_f(prim.get('mean_R'), 6)}"
                  + (f"; place among the 12: {cmp_['mean']['place_among_12']}; ten-system mean "
                     f"{_f(cmp_['mean']['fleet_mean_R'], 6)}" if cmp_ else ""), ""]
            if cmp_:
                L += ["Reference systems (R per condition, recomputed with the same draw):", "",
                      "| system | " + " | ".join(cmp_["conditions"]) + " | mean R |",
                      "|---|" + "---|" * (len(cmp_["conditions"]) + 1)]
                means = {x["row"]: x["mean_R"] for x in cmp_["mean"]["reference"]}
                for x in cmp_["mean"]["reference"]:
                    cells = []
                    for c in cmp_["conditions"]:
                        hit = next(y for y in cmp_["conditions"][c]["reference"] if y["row"] == x["row"])
                        cells.append(f"{_f(hit['R'])}{_ci(hit['R_ci95'])}")
                    L.append(f"| {x['model_id']} | " + " | ".join(cells) + f" | {_f(means[x['row']], 6)} |")
                L.append("")
    return "\n".join(L) + "\n"


def toml_block(results: dict, row: str) -> tuple[str | None, str]:
    """(block or None, reason). Printed only for a full, complete, pixel-exact run that covers C1."""
    r = results["rows"][row]
    comps = r["components"]
    if results["set"] != "full":
        return None, "smoke runs print no block"
    if "C1" not in comps:
        return None, "the block needs component C1"
    for comp, cr in comps.items():
        if not cr.get("complete"):
            return None, f"{comp} is incomplete"
        if not cr.get("pixel_exact"):
            return None, f"{comp} is not pixel-exact"
    c1 = comps["C1"]
    devices = {cr["device"] for cr in comps.values()}
    pbs = {cr["page_batch"] for cr in comps.values()}
    if len(devices) != 1 or len(pbs) != 1:
        return None, "the components ran with different devices or page batches"
    p1 = c1["query_sets"][REFERENCE_QUERY_SET]["per_condition"]
    cleans = {round(v["clean_mean_ndcg5"], 15) for v in p1.values()}
    lines = ["[realcapture]", f'protocol = "{PROTOCOL}"', f'data_version = "{results["data_version"]}"',
             f'runner = "{results["runner"]}"', f'model_revision = "{r.get("model_revision") or ""}"',
             f'code_commit = "{results["code_commit"]}"   # information only; "+dirty" or "unknown" allowed',
             f'query_set = "{REFERENCE_QUERY_SET}"', 'mode = "paired"', f'device = "{devices.pop().split(":")[0]}"',
             f"page_batch = {pbs.pop()}", f"query_batch = {c1['query_batch']}", "pixel_exact = true",
             f"c1_mean = {c1['query_sets'][REFERENCE_QUERY_SET]['mean_R']:.6f}"]
    lines += [f"c1_{c} = {v['R']:.6f}" for c, v in p1.items()]
    if len(cleans) != 1:
        return None, "the C1 conditions disagree on the clean nDCG@5 (incomplete run)"
    lines.append(f"c1_clean_ndcg5 = {next(iter(p1.values()))['clean_mean_ndcg5']:.6f}")
    if "C2" in comps:
        c2 = comps["C2"]["query_sets"][REFERENCE_QUERY_SET]
        lines.append(f"c2_mean = {c2['mean_R']:.6f}")
        lines += [f"c2_{c} = {v['R']:.6f}" for c, v in c2["per_condition"].items()]
    lines.append(f'source = "scripts/run_realcapture.py (protocol {PROTOCOL})"')
    return "\n".join(lines) + "\n", "ok"


def write_outputs(run_dir: Path, results: dict, comparisons: dict, per_query: dict, composed: dict) -> dict:
    run_dir = Path(run_dir)
    write_json(run_dir / "results.json", _finite(results))
    for comp, rows in per_query.items():
        write_jsonl(run_dir / f"per_query_{comp}.jsonl", rows)
    for comp, arrs in composed.items():
        write_composed(run_dir / f"composed_{comp}.npz", arrs)
    (run_dir / "report.md").write_bytes(render_report(results, comparisons).encode("utf-8"))
    blocks = {}
    for row in results["rows"]:
        block, why = toml_block(results, row)
        p = run_dir / f"realcapture_{row}.toml"
        if block is None:
            p.unlink(missing_ok=True)
        else:
            p.write_bytes(block.encode("utf-8"))
        blocks[row] = (block, why)
    return blocks
