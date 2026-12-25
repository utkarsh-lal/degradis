"""The swap and the totals of the real-capture check (numpy only; no torch, no data, no network)."""
from __future__ import annotations

import numpy as np
import pytest

from docrobust.realcapture import aggregate as A
from docrobust.realcapture import swap


def _ndcg_ref(S: np.ndarray, g: np.ndarray) -> np.ndarray:
    from docrobust.eval.metrics import ndcg_at_k

    nq, nd = S.shape
    docids = [f"d{j:03d}" for j in range(nd)]
    qids = [f"q{i:03d}" for i in range(nq)]
    run = {q: dict(zip(docids, S[i].tolist())) for i, q in enumerate(qids)}
    qrels = {q: {docids[g[i]]: 1} for i, q in enumerate(qids)}
    per, _ = ndcg_at_k(run, qrels, 5)
    return np.array([per[q] for q in qids])


def _tie_heavy(seed: int, nq: int = 40, nd: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    S = swap.cast16(np.round(rng.normal(0, 1, (nq, nd)) * 4) / 4)      # coarse grid: many exact ties
    return S, rng.integers(0, nd, nq)


def test_nd5_rows_equals_ndcg_at_k_on_tie_heavy_matrices():
    for seed in range(3):
        S, g = _tie_heavy(seed)
        ours = swap.nd5_rows(S, S[np.arange(len(g)), g], g, own_excluded=False)
        assert np.max(np.abs(ours - _ndcg_ref(S, g))) < 1e-12


def test_swap_path_equals_ndcg_at_k_with_the_gold_column_replaced():
    S, g = _tie_heavy(4)
    rng = np.random.default_rng(5)
    ar = np.arange(len(g))
    inserted = S[ar, g] + rng.choice([-1.0, -0.25, 0.0, 0.25, 1.0], len(g))   # lands on existing values: ties
    full = S.copy()
    full[ar, g] = inserted
    ours = swap.nd5_rows(S, inserted, g, own_excluded=True)                 # own stored clean score excluded
    assert np.max(np.abs(ours - _ndcg_ref(full, g))) < 1e-12


def _compact_rows(S: np.ndarray, g: np.ndarray) -> list[dict]:
    rows = []
    for i in range(S.shape[0]):
        cols, vals = swap.compact_row(S[i], int(g[i]))
        rows.append({"qid": f"q{i:03d}", "gold": int(g[i]), "clean": float(S[i, g[i]]), "competitor_cols": cols,
                     "competitor_scores": vals})
    return rows


@pytest.mark.parametrize("kind", ["random", "tie_heavy", "fifth_ties"])
def test_expand_compact_matches_the_full_matrix(kind):
    rng = np.random.default_rng(11)
    nq, nd = 50, 40
    if kind == "random":
        S = swap.cast16(rng.normal(0, 1, (nq, nd)))
        g = rng.integers(0, nd, nq)
    elif kind == "tie_heavy":
        S, g = _tie_heavy(12, nq, nd)
    else:  # many pages tie exactly with the fifth-highest other page
        S = swap.cast16(np.round(rng.normal(0, 1, (nq, nd)) * 2) / 2)
        g = rng.integers(0, nd, nq)
        for i in range(nq):
            others = np.sort(np.delete(S[i], g[i]))[::-1]
            S[i, np.flatnonzero(S[i] == others[4])[:3]] = others[4]
    rows = _compact_rows(S, g)
    E = swap.expand_compact(rows, nd)
    ar = np.arange(nq)
    assert np.array_equal(swap.nd5_rows(S, S[ar, g], g, False), swap.nd5_rows(E, E[ar, g], g, False))
    for shift in (-3.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0):
        ins = S[ar, g] + shift
        assert np.array_equal(swap.nd5_rows(S, ins, g, True), swap.nd5_rows(E, ins, g, True))
    for i in range(nq):                                          # insert exactly at competitor values (ties)
        for v in rows[i]["competitor_scores"]:
            ins = S[ar, g].copy()
            ins[i] = v
            assert swap.nd5_rows(S, ins, g, True)[i] == swap.nd5_rows(E, ins, g, True)[i]
    assert all(len(r["competitor_cols"]) >= 5 and r["gold"] not in r["competitor_cols"] for r in rows)
    assert E.min() < min(min(r["competitor_scores"]) for r in rows)


def _toy_component(seed: int = 3, n_pool: int = 12, conds=("a", "b")):
    rng = np.random.default_rng(seed)
    pool = [f"p{j:02d}" for j in range(n_pool)]
    gold_pages = [pool[j] for j in (0, 0, 1, 2, 2, 2, 5)]
    qids = [f"q{i}" for i in range(len(gold_pages))]
    S = swap.cast16(rng.normal(0, 1, (len(qids), n_pool)))
    ids, block = [], []
    for p in sorted(set(gold_pages)):
        for kind in ["fresh"] + [f"cap|{c}" for c in conds]:
            ids.append(f"{kind}|{p}")
            block.append(rng.normal(0, 1, len(qids)).astype(np.float32))
    return S, qids, gold_pages, pool, ids, np.stack(block)


def test_compose_component_missing_capture_gives_nan_and_extra_items_change_nothing():
    S, qids, gold, pool, ids, block = _toy_component()
    full = swap.compose_component(S, qids, gold, pool, ids, block, ("a", "b"))
    keep = [i for i, iid in enumerate(ids) if iid != "cap|b|p02"]
    part = swap.compose_component(S, qids, gold, pool, [ids[i] for i in keep], block[keep], ("a", "b"))
    aff_gold = [gold[i] for i in part["aff_idx"]]
    miss = np.array([p == "p02" for p in aff_gold])
    assert np.all(np.isnan(part["paired__b"][miss])) and np.all(np.isfinite(part["paired__b"][~miss]))
    assert np.array_equal(part["paired__a"], full["paired__a"])
    extra_ids = ids + ["gray|p00", "cap|a|p09", "fresh|p09"]
    extra = np.vstack([block, np.ones((3, len(qids)), dtype=np.float32)])
    sup = swap.compose_component(S, qids, gold, pool, extra_ids, extra, ("a", "b"))
    for k in full:
        assert np.array_equal(full[k], sup[k], equal_nan=full[k].dtype.kind == "f"), k
    assert [gold[i] for i in full["aff_idx"]] == sorted(gold)      # aff order: pages sorted, then qid order


def test_compose_from_scores_equals_compose_on_the_full_matrix():
    S, qids, gold, pool, ids, block = _toy_component(seed=8)
    full = swap.compose_component(S, qids, gold, pool, ids, block, ("a", "b"))
    col = {iid: i for i, iid in enumerate(ids)}
    rows = []
    for i, q in enumerate(qids):
        g = pool.index(gold[i])
        cols, vals = swap.compact_row(S[i], g)
        rows.append({"qid": q, "gold": g, "clean": float(S[i, g]),
                     "fresh": float(swap.cast16(block[col[f"fresh|{gold[i]}"], i])),
                     "capture": {c: float(swap.cast16(block[col[f"cap|{c}|{gold[i]}"], i])) for c in ("a", "b")},
                     "competitor_cols": cols, "competitor_scores": vals})
    new = swap.compose_from_scores(rows, gold, pool, ("a", "b"))
    for k in ("clean_nd", "aff_idx", "paired__a", "direct__b", "control_direct", "drift_fresh_minus_stored"):
        assert np.array_equal(full[k], new[k], equal_nan=True), k


def test_float16_overflow_is_an_error():
    S, qids, gold, pool, ids, block = _toy_component()
    block[ids.index("cap|a|p00"), 0] = 1e6
    with pytest.raises(swap.Float16Overflow):
        swap.compose_component(S, qids, gold, pool, ids, block, ("a", "b"))
    with pytest.raises(swap.Float16Overflow):
        swap.cast16_checked(np.array([70000.0]))


def _page_fixture(seed: int = 0, n: int = 40):
    rng = np.random.default_rng(seed)
    cl = rng.random(n)
    sw = cl * rng.random(n)
    valid = rng.random(n) < 0.6
    P = [f"p{i:02d}" for i in range(n)]
    arrs = {"aff_idx": np.arange(n), "gold": np.array(P), "clean_nd": cl, "paired__c": np.where(valid, sw, np.nan),
            "direct__c": np.where(valid, sw, np.nan)}
    return arrs, P, valid, cl, sw


def test_sums_run_over_the_full_page_list_with_zeros():
    arrs, P, valid, cl, sw = _page_fixture()
    exp = A.Expected(P, {"c": valid}, ["C1"] * len(P))
    st = A.condition_stats(arrs, np.ones(len(P), dtype=bool), exp, ("c",))
    full_rule = np.where(valid, sw, 0.0).sum() / np.where(valid, cl, 0.0).sum()
    valid_only = sw[valid].sum() / cl[valid].sum()
    assert full_rule != valid_only                               # the fixture differs in the last bit
    assert st["per_condition"]["c"]["R"] == full_rule
    assert st["per_condition"]["c"]["n_pages"] == int(valid.sum()) and st["complete"]


def test_valid_page_rule_and_completeness():
    arrs, P, valid, cl, sw = _page_fixture(seed=2)
    exp = A.Expected(P, {"c": valid}, ["C1"] * len(P))
    in_q = np.ones(len(P), dtype=bool)
    assert A.condition_stats(arrs, in_q, exp, ("c",))["complete"]
    broken = dict(arrs)
    broken["paired__c"] = arrs["paired__c"].copy()
    broken["paired__c"][np.flatnonzero(valid)[0]] = np.nan          # a capture missing from the run
    st = A.condition_stats(broken, in_q, exp, ("c",))
    assert not st["complete"] and st["missing_pages"]["c"] == 1
    sel = in_q.copy()
    sel[::2] = False                                                  # a query set selects half of the queries
    st = A.condition_stats(arrs, sel, exp, ("c",))
    assert st["per_condition"]["c"]["n_queries"] == int((valid & sel).sum())


def test_ratio_strat_counts_and_pct_ci():
    assert np.isnan(A.ratio(1.0, 1e-13)) and A.ratio(1.0, 4.0) == 0.25
    W1 = A.strat_counts(["x"] * 7 + ["y"] * 3, 200, "lab")
    assert np.array_equal(W1, A.strat_counts(["x"] * 7 + ["y"] * 3, 200, "lab"))
    assert not np.array_equal(W1, A.strat_counts(["x"] * 7 + ["y"] * 3, 200, "other"))
    assert np.all(W1[:, :7].sum(axis=1) == 7) and np.all(W1[:, 7:].sum(axis=1) == 3)
    assert A.seed_from("abc") == int("ba7816bf", 16)
    assert A.pct_ci([np.nan, 1.0, 2.0, np.inf, 3.0]) == A.pct_ci([1.0, 2.0, 3.0]) == [1.0, 3.0]
    lo, hi = A.pct_ci(np.arange(1, 1001, dtype=float))
    assert (lo, hi) == (25.0, 975.0)
    assert all(np.isnan(A.pct_ci([np.nan])))
    assert A.neutral_label("C1", "primary") == "degradis-realcapture-1|C1|primary"
