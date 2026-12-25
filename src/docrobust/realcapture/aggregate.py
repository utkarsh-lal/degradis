"""Totals of the real-capture check: R per condition, its page-cluster bootstrap interval, and the means (numpy only).

R for one system and one condition is a ratio of sums over pages:

    R = sum over pages p in P of [valid_c(p) * sum of paired nDCG@5 of p's queries]
        / sum over pages p in P of [valid_c(p) * sum of clean nDCG@5 of p's queries]

P is the full sorted list of gold pages (of the query set) that have captures; it is shared by all conditions.
valid_c(p) is true when page p has a capture of condition c with a finite dCER. Both sums run over the FULL list P
with zeros for invalid pages: summing only the valid pages changes the last bits of a few C2 values.

Interval: pages are resampled with replacement (within each stratum: C1 one stratum, C2 the chain of the page's
capture), B times, with counts drawn by numpy's PCG64 seeded from sha256 of "<label>|<stratum>"; the 95% interval
is the nearest-rank 2.5% and 97.5% values of the finite replicate ratios. The default label is
"degradis-realcapture-1|<component>|<query set>".
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from docrobust.realcapture import PROTOCOL

EPS = 1e-12


def seed_from(label: str) -> int:
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)


def generator(label: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed_from(label)))


def neutral_label(component: str, query_set: str) -> str:
    return f"{PROTOCOL}|{component}|{query_set}"


def strat_counts(strata: list[str], B: int, label: str) -> np.ndarray:
    """(B x n) multinomial resample counts, pages resampled with replacement within each stratum."""
    strata = list(strata)
    W = np.zeros((B, len(strata)), dtype=np.float64)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(strata):
        groups[s].append(i)
    for s in sorted(groups):
        idx = np.array(groups[s])
        g = generator(f"{label}|{s}")
        W[:, idx] = g.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=B)
    return W


def ratio(num, den):
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(den) > EPS, num / np.where(np.abs(den) > EPS, den, 1.0), np.nan)


def pct_ci(v) -> list[float]:
    """Nearest-rank 95% interval of the finite values (non-finite values are dropped first)."""
    a = np.asarray(v, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not a.size:
        return [float("nan"), float("nan")]
    s = np.sort(a)
    n = s.size
    return [float(s[max(0, math.ceil(0.025 * n) - 1)]), float(s[max(0, math.ceil(0.975 * n) - 1)])]


# ----------------------------------------------------------------------------- the expected pages
@dataclass
class Expected:
    """What a complete run must cover for one component and query set."""

    pages: list[str]                 # P: sorted gold pages of the query set that have captures
    valid: dict[str, np.ndarray]     # condition -> bool over P (a capture with a finite dCER)
    strata: list[str]                # bootstrap stratum of each page of P


def expected_sets(component: str, queries: list[dict], captures: list[dict], query_set: str,
                  conditions) -> Expected:
    gold = {q["gold_page"] for q in queries if query_set in q["sets"]}
    have = defaultdict(dict)
    for c in captures:
        have[c["page_id"]][c["condition"]] = c
    P = sorted(p for p in gold if p in have)
    valid = {}
    for cond in conditions:
        valid[cond] = np.array([cond in have[p] and have[p][cond].get("dcer") is not None
                                and math.isfinite(have[p][cond]["dcer"]) for p in P], dtype=bool)
    if component == "C1":
        strata = ["C1"] * len(P)
    else:
        strata = [next(iter(sorted(have[p])), "unknown") if len(have[p]) == 1 else "unknown" for p in P]
    return Expected(P, valid, strata)


# ----------------------------------------------------------------------------- per-condition totals
def page_sums(arrs: dict, in_q: np.ndarray, P: list[str], conditions) -> dict:
    """Per-page counts and sums over the affected queries of the set, on the full list P."""
    aff = arrs.get("aff_idx", np.zeros(0, dtype=np.int64))
    mask = in_q[aff]
    q_idx = aff[mask]
    q_page = arrs["gold"][q_idx].astype(str)
    q_clean = arrs["clean_nd"][q_idx]
    pos = {p: i for i, p in enumerate(P)}
    idx = np.array([pos.get(p, -1) for p in q_page], dtype=np.int64)
    keep = idx >= 0
    idx = idx[keep]
    n = len(P)
    nq = np.bincount(idx, minlength=n).astype(np.float64)
    clean = np.bincount(idx, weights=q_clean[keep], minlength=n)
    out = {"nq": nq, "clean": clean, "swap": {}, "direct": {}, "valid": {}, "n_outside": int((~keep).sum())}
    for c in conditions:
        v = arrs[f"paired__{c}"][mask][keep]
        bad = np.bincount(idx, weights=(~np.isfinite(v)).astype(np.float64), minlength=n) > 0
        out["swap"][c] = np.bincount(idx, weights=np.where(np.isfinite(v), v, 0.0), minlength=n)
        out["valid"][c] = (nq > 0) & ~bad
        dv = arrs[f"direct__{c}"][mask][keep]
        out["direct"][c] = np.bincount(idx, weights=np.where(np.isfinite(dv), dv, 0), minlength=n)
    return out


def condition_stats(arrs: dict, in_q: np.ndarray, exp: Expected, conditions, W: np.ndarray | None = None) -> dict:
    """{"per_condition": {c: {R, R_ci95, R_direct, n_pages, n_queries, clean_mean_ndcg5}}, "complete": bool, ...}.
    complete: the run's own valid pages ((queries > 0) and every paired value finite) equal the expected ones."""
    s = page_sums(arrs, in_q, exp.pages, conditions)
    per = {}
    for c in conditions:
        valid = exp.valid[c]
        cl = np.where(valid, s["clean"], 0.0)
        sw = np.where(valid, s["swap"][c], 0.0)
        nq = np.where(valid, s["nq"], 0.0)
        R = float(ratio(sw.sum(), cl.sum()))
        R_direct = float(ratio(np.where(valid, s["direct"][c], 0).sum(), cl.sum()))
        d = {"R": R, "R_ci95": pct_ci(ratio(W @ sw, W @ cl)) if W is not None else None, "R_direct": R_direct,
             "n_pages": int(valid.sum()), "n_queries": int(nq.sum()),
             "clean_mean_ndcg5": float(cl.sum() / max(nq.sum(), EPS))}
        per[c] = d
    missing = {c: int(np.sum(exp.valid[c] & ~s["valid"][c])) for c in conditions}
    extra = {c: int(np.sum(~exp.valid[c] & s["valid"][c])) for c in conditions}
    complete = all(np.array_equal(s["valid"][c], exp.valid[c]) for c in conditions) and s["n_outside"] == 0
    return {"per_condition": per, "complete": bool(complete), "missing_pages": missing, "extra_pages": extra,
            "queries_outside_pages": s["n_outside"]}


def mean_r(per_condition: dict, mean_conditions) -> float:
    return float(np.mean([per_condition[c]["R"] for c in mean_conditions]))


def fleet_means(per_system: dict[str, dict], fleet_rows: list[str], conditions, mean_conditions) -> dict:
    """The fleet's per-condition means of R and R_direct, in fleet order, and the mean of the systems' mean R."""
    out = {"per_condition": {}, "mean_R": None}
    for c in conditions:
        out["per_condition"][c] = {"R": float(np.mean([per_system[r]["per_condition"][c]["R"] for r in fleet_rows])),
                                   "R_direct": float(np.mean([per_system[r]["per_condition"][c]["R_direct"]
                                                              for r in fleet_rows]))}
    out["mean_R"] = float(np.mean([per_system[r]["mean_R"] for r in fleet_rows]))
    return out
