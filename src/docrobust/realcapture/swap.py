"""The gold-page swap of the real-capture check (numpy only).

For a query q with answering (gold) page p, only p's column of the clean score matrix changes; every other pool page
keeps its clean score. Paired mode, the reference mode, inserts S[q, p] + (s_capture - s_fresh), where s_fresh is the
clean page re-embedded in the same pass as the capture, so run-to-run drift cancels. Direct insertion of s_capture
and the clean re-embed inserted directly (the control) are diagnostics.

Precision: every score is cast to float16 storage precision first (float32 -> float16 -> float64), and the inserted
paired value is a float64 sum that is not rounded again. nDCG@5 follows trec_eval for one relevant page:
rank = 1 + #{other pages scoring higher} + #{pages scoring equal with a higher column index (docid)}, columns in
ascending page-id order, so ties go to the higher docid.

Compact exact scores: ``realcapture/c*/scores.jsonl`` ships, per system and query, the gold page's clean, fresh and
capture scores plus every other pool page scoring at least the fifth-highest other page. ``expand_compact`` fills
the rest with a sentinel below every shipped value; that is enough to reproduce every nDCG@5 of the swap exactly,
because a page outside that set can never reach rank 5.
"""
from __future__ import annotations

import numpy as np


class Float16Overflow(ValueError):
    """A score is not finite after the cast to float16 storage precision."""


def cast16(x) -> np.ndarray:
    """float32 -> float16 -> float64: the storage precision every metric is computed from."""
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float64)


def cast16_checked(x, what: str = "score") -> np.ndarray:
    with np.errstate(over="ignore"):
        a = cast16(x)
    if not np.all(np.isfinite(a)):
        bad = np.asarray(x, dtype=np.float64)
        n = int(np.sum(~np.isfinite(a) & np.isfinite(bad)))
        raise Float16Overflow(f"{n} {what} value(s) overflow float16 (|x| > 65504) or are not finite")
    return a


def nd5_rows(comp: np.ndarray, gold_scores: np.ndarray, g: np.ndarray, own_excluded: bool) -> np.ndarray:
    """Per-query nDCG@5 of a gold page scoring gold_scores against the rows of comp (trec_eval ties:
    rank = 1 + #{j != g: s_j > s_g or (s_j == s_g and docid_j > docid_g)}; columns docid-ascending).
    own_excluded: the gold column of comp holds the page's own stored clean score, which never competes."""
    n_q, n_d = comp.shape
    ar = np.arange(n_q)
    cols = np.arange(n_d)
    gt = (comp > gold_scores[:, None]).sum(axis=1)
    if own_excluded:
        gt = gt - (comp[ar, g] > gold_scores)
    eq_hi = ((comp == gold_scores[:, None]) & (cols[None, :] > g[:, None])).sum(axis=1)
    rank = (1 + gt + eq_hi).astype(np.float64)
    return np.where(rank <= 5.0, 1.0 / np.log2(rank + 1.0), 0.0)


# ----------------------------------------------------------------------------- compact exact scores
def compact_row(S_row: np.ndarray, g: int) -> tuple[list[int], list[float]]:
    """Columns (ascending, never g) and values of every other page scoring at least the fifth-highest other page."""
    others = np.delete(S_row, g)
    k = min(5, others.size)
    fifth = np.sort(others)[::-1][k - 1]
    cols = [j for j in np.flatnonzero(S_row >= fifth).tolist() if j != g]
    return cols, [float(S_row[j]) for j in cols]


def sentinel_of(rows: list[dict]) -> float:
    """min over the clean and competitor scores of the rows, minus 1.0."""
    vals = [r["clean"] for r in rows] + [v for r in rows for v in r["competitor_scores"]]
    return float(min(vals)) - 1.0


def expand_compact(rows: list[dict], n_pool: int) -> np.ndarray:
    """(len(rows) x n_pool) float64 clean scores: shipped values in place, the sentinel everywhere else."""
    S = np.full((len(rows), n_pool), sentinel_of(rows) if rows else 0.0, dtype=np.float64)
    for i, r in enumerate(rows):
        S[i, int(r["gold"])] = r["clean"]
        if r["competitor_cols"]:
            S[i, np.asarray(r["competitor_cols"], dtype=np.int64)] = np.asarray(r["competitor_scores"], dtype=np.float64)
    return S


# ----------------------------------------------------------------------------- composition
def _swap_family(S, block, col, qidx_of, pages, dpos, variant_keys, n_aff, aff_pos):
    """Paired and direct nDCG@5 for every (condition, affected query); control = fresh inserted directly."""
    paired = {v: np.full(n_aff, np.nan) for v in variant_keys}
    direct = {v: np.full(n_aff, np.nan) for v in variant_keys}
    control = np.full(n_aff, np.nan)
    drift = np.full(n_aff, np.nan)
    for p in pages:
        fk = f"fresh|{p}"
        if fk not in col:
            continue
        qidx = qidx_of[p]
        pos = aff_pos[p]
        comp = S[qidx]
        g = np.full(len(qidx), dpos[p], dtype=np.int64)
        stored = S[qidx, dpos[p]]
        fresh = cast16_checked(block[col[fk]][qidx], "fresh")
        drift[pos] = fresh - stored
        control[pos] = nd5_rows(comp, fresh, g, own_excluded=True)
        for v, key in variant_keys.items():
            k = key.format(p=p)
            if k not in col:
                continue
            sv = cast16_checked(block[col[k]][qidx], "capture")
            paired[v][pos] = nd5_rows(comp, stored + (sv - fresh), g, own_excluded=True)
            direct[v][pos] = nd5_rows(comp, sv, g, own_excluded=True)
    return paired, direct, control, drift


def compose_component(S: np.ndarray, qids: list[str], gold_pages: list[str], pool: list[str],
                      capture_ids: list[str], capture_block: np.ndarray, conditions) -> dict[str, np.ndarray]:
    """The swap for one system and one component.

    S             (n_q x n_pool) clean scores at float16 precision (rows = qids, columns = pool, sorted page ids)
    capture_ids   item ids of the capture pass ("fresh|<page>", "cap|<condition>|<page>")
    capture_block (n_items x n_q) float32 scores of those items against the same qids
    Output keys: qids, gold, clean_nd, pool, aff_idx, control_direct, drift_fresh_minus_stored, paired__<c> and
    direct__<c>. paired__* and direct__* follow aff_idx order (pages sorted, then qid order), not qid order.
    """
    dpos = {p: j for j, p in enumerate(pool)}
    n_q = len(qids)
    if S.shape != (n_q, len(pool)):
        raise ValueError(f"score matrix shape {S.shape} != ({n_q}, {len(pool)})")
    if not np.all(np.isfinite(S)):
        raise Float16Overflow("the clean score matrix holds a value that is not finite at float16 precision")
    ar = np.arange(n_q)
    g_all = np.array([dpos[p] for p in gold_pages], dtype=np.int64)
    clean_nd = nd5_rows(S, S[ar, g_all], g_all, own_excluded=False)
    arrays: dict[str, np.ndarray] = {"qids": np.array(qids), "gold": np.array(gold_pages), "clean_nd": clean_nd,
                                     "pool": np.array(pool)}
    qidx_of: dict[str, list[int]] = {}
    for i, p in enumerate(gold_pages):
        qidx_of.setdefault(p, []).append(i)
    qidx = {p: np.array(v, dtype=np.int64) for p, v in qidx_of.items()}
    col = {iid: i for i, iid in enumerate(capture_ids)}
    pages = sorted({iid.split("|", 1)[1] for iid in capture_ids if iid.startswith("fresh|")})
    pages = [p for p in pages if p in qidx]
    aff_idx = np.concatenate([qidx[p] for p in pages]) if pages else np.zeros(0, dtype=np.int64)
    aff_pos, off = {}, 0
    for p in pages:
        aff_pos[p] = np.arange(off, off + len(qidx[p]))
        off += len(qidx[p])
    keys = {c: f"cap|{c}|{{p}}" for c in conditions}
    paired, direct, control, drift = _swap_family(S, capture_block, col, qidx, pages, dpos, keys, len(aff_idx),
                                                  aff_pos)
    arrays["aff_idx"] = aff_idx
    arrays["control_direct"] = control
    arrays["drift_fresh_minus_stored"] = drift
    for c in conditions:
        arrays[f"paired__{c}"] = paired[c]
        arrays[f"direct__{c}"] = direct[c]
    return arrays


def capture_block_from_scores(rows: list[dict], gold_pages: list[str], conditions) -> tuple[list[str], np.ndarray]:
    """Rebuild a capture-pass block from compact rows (one system, rows in qid order): one fresh item per gold page
    and one item per capture; each item holds its page's queries' values and zeros elsewhere (never read)."""
    n_q = len(rows)
    by_page: dict[str, list[int]] = {}
    for i, p in enumerate(gold_pages):
        by_page.setdefault(p, []).append(i)
    ids: list[str] = []
    block: list[np.ndarray] = []
    for p in sorted(by_page):
        idx = by_page[p]
        fresh = [rows[i]["fresh"] for i in idx]
        if all(v is None for v in fresh):
            continue
        if any(v is None for v in fresh):
            raise ValueError(f"page {p}: fresh score missing for some of its queries")
        vec = np.zeros(n_q, dtype=np.float32)
        vec[idx] = np.asarray(fresh, dtype=np.float32)
        ids.append(f"fresh|{p}")
        block.append(vec)
        for c in conditions:
            vals = [rows[i]["capture"].get(c) for i in idx]
            if all(v is None for v in vals):
                continue
            if any(v is None for v in vals):
                raise ValueError(f"page {p}: capture score of {c} missing for some of its queries")
            vec = np.zeros(n_q, dtype=np.float32)
            vec[idx] = np.asarray(vals, dtype=np.float32)
            ids.append(f"cap|{c}|{p}")
            block.append(vec)
    return ids, (np.stack(block) if block else np.zeros((0, n_q), dtype=np.float32))


def compose_from_scores(rows: list[dict], gold_pages: list[str], pool: list[str], conditions) -> dict[str, np.ndarray]:
    """expand_compact + compose_component for one system (rows in qid order)."""
    S = expand_compact(rows, len(pool))
    ids, block = capture_block_from_scores(rows, gold_pages, conditions)
    return compose_component(S, [r["qid"] for r in rows], gold_pages, pool, ids, block, conditions)


def code_path_check(S: np.ndarray, qids: list[str], docids: list[str], gold: dict[str, str], nd: np.ndarray,
                    chunk: int = 200) -> float:
    """Max |nd5_rows - docrobust.eval.metrics.ndcg_at_k| over every query (the code-path check; 0.0 expected)."""
    from docrobust.eval.metrics import ndcg_at_k

    worst = 0.0
    for s in range(0, len(qids), chunk):
        sl = range(s, min(len(qids), s + chunk))
        run = {qids[i]: dict(zip(docids, S[i].tolist())) for i in sl}
        qrels = {qids[i]: {gold[qids[i]]: 1} for i in sl}
        per_q, _ = ndcg_at_k(run, qrels, 5)
        worst = max(worst, max(abs(per_q[qids[i]] - nd[i]) for i in sl))
    return float(worst)
