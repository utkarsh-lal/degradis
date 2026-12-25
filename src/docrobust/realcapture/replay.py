"""Self-test of the real-capture runner: replay the shipped scores of one system through the whole runner on the CPU.

No download and no model are needed. ReplayItemSource gives every item a tiny 2x2x3 uint8 image that encodes the
item's index. ReplayRetriever (scoring "dot") embeds a query, whose text is its qid, as a one-hot float16 vector over
the payload rows, and a page image as the float16 vector of its stored scores: for a pool page, the page's column of
expand_compact; for a fresh or capture item, the shipped value in the rows whose gold page it is and 0 elsewhere. A
one-hot float32 dot product returns each stored float16 value exactly, and the float16 cast of a float16 value is
itself, so the runner's real code path (payload, item lists and order, page grouping, explicit device and
score_matrix, transposition, float32 chunk storage, resume, composition and totals) must reproduce reference.json
exactly. Any error in that path shows up as a mismatch.
"""
from __future__ import annotations

import numpy as np

from docrobust.realcapture.swap import expand_compact


class ReplayItemSource:
    """item id -> a 2x2x3 uint8 image holding the item's index (12 bytes, big-endian)."""

    def __init__(self, item_ids: list[str]):
        self.ids = list(item_ids)
        self.index = {iid: i for i, iid in enumerate(self.ids)}
        if len(self.index) != len(self.ids):
            raise ValueError("duplicate item ids")

    def image(self, item_id: str) -> np.ndarray:
        k = self.index[item_id]
        return np.frombuffer(int(k).to_bytes(12, "big"), dtype=np.uint8).reshape(2, 2, 3).copy()

    @staticmethod
    def decode(img) -> int:
        a = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
        if a.shape != (2, 2, 3):
            raise ValueError(f"not a replay image: shape {a.shape}")
        return int.from_bytes(a.tobytes(), "big")

    def expected_checksum(self, item_id: str) -> str:
        from docrobust.realcapture.pixels import pixel_checksum

        return pixel_checksum(self.image(item_id))


class ReplayRetriever:
    """A dot-product 'retriever' whose scores are the shipped scores of one system."""

    scoring = "dot"

    def __init__(self, row: str, rows: list[dict], gold_pages: list[str], pool: list[str], source: ReplayItemSource,
                 model_id: str | None = None):
        self.row = row
        self.model_id = model_id or f"replay/{row}"
        self.loaded_revision = None
        self.qpos = {r["qid"]: i for i, r in enumerate(rows)}
        self.n = len(rows)
        self.source = source
        S = expand_compact(rows, len(pool))
        floor = min([r["clean"] for r in rows] + [v for r in rows for v in r["competitor_scores"]])
        below = S < floor                                   # the sentinel positions
        S16 = S.astype(np.float16)                          # shipped values are exact float16 values
        sentinel = np.float16(floor - 1.0)
        if not sentinel < np.float16(floor):                # keep the sentinel strictly below every shipped value
            sentinel = np.nextafter(np.float16(floor), np.float16(-np.inf))
        S16[below] = sentinel
        self.vectors: dict[str, np.ndarray] = {}
        for j, p in enumerate(pool):
            self.vectors[f"pool|{p}"] = np.ascontiguousarray(S16[:, j])
        by_page: dict[str, list[int]] = {}
        for i, p in enumerate(gold_pages):
            by_page.setdefault(p, []).append(i)
        for p, idx in by_page.items():
            fresh = [rows[i]["fresh"] for i in idx]
            if any(v is None for v in fresh):
                continue
            v = np.zeros(self.n, dtype=np.float16)
            v[idx] = np.asarray(fresh, dtype=np.float16)
            self.vectors[f"fresh|{p}"] = v
            for c in rows[idx[0]]["capture"]:
                vals = [rows[i]["capture"].get(c) for i in idx]
                if any(x is None for x in vals):
                    continue
                v = np.zeros(self.n, dtype=np.float16)
                v[idx] = np.asarray(vals, dtype=np.float16)
                self.vectors[f"cap|{c}|{p}"] = v

    def embed_queries(self, texts, batch_size: int = 16):
        import torch

        out = []
        for qid in texts:
            v = torch.zeros(self.n, dtype=torch.float16)
            v[self.qpos[qid]] = 1.0
            out.append(v)
        return out

    def embed_pages(self, images, batch_size: int = 4):
        import torch

        out = []
        for img in images:
            iid = self.source.ids[self.source.decode(img)]
            out.append(torch.from_numpy(self.vectors[iid].copy()))
        return out
