"""Embedding passes of the real-capture check: retriever loading, the fixed query payload, fixed items and chunks.

What is embedded never depends on options:

- queries: the released union (every row of queries.jsonl, sorted by qid; redacted texts rebuilt first), embedded
  once per component and system with embed_queries(texts, batch_size=16) and saved to <run>/<comp>/queries.pt;
- pool pass: "pool|<page>" for every pool page in sorted order, cut into consecutive chunks of chunk_items;
- capture pass: for every gold page of the payload that has captures (sorted), "fresh|<page>" (the clean page
  re-embedded) then "cap|<condition>|<page>" for each capture sorted by condition. Chunks are runs of whole page
  groups with at most chunk_items items, so a page's fresh item and its captures share a process and a session.

Per chunk, per system: embeddings = embed_pages(images, batch_size=page_batch); scores = score_matrix(query
embeddings, embeddings, scoring, device=device); stored as float32 (items x queries) "scores__<row>" with the item
ids and pixel checksums in chunk_NNNNN.npz (written to a .tmp file, then renamed). A killed run resumes at the first
missing chunk; a resume with another device, batch, model, revision, payload or data version is refused.
"""
from __future__ import annotations

import importlib
import inspect
import io
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from docrobust.realcapture import QUERY_BATCH, repo_root
from docrobust.realcapture.artifacts import payload_sha256

PASSES = ("pool", "capture")


class RunRefused(RuntimeError):
    """The run cannot start or resume as asked (exit code 2)."""


class RunFailed(RuntimeError):
    """A check failed during the run (exit code 1)."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, obj, indent: int | None = 1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent) + "\n").encode("utf-8"))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- retrievers
def _call_supported(fn, **kwargs):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**kwargs)


def _group_loader(group: str, specs: list[dict]):
    """An encode group's shared-views loader: the spec's group_loader (callable or attribute name of its module),
    else the module convention load_<group_slug>_dual."""
    for spec in specs:
        loader = spec.get("group_loader")
        if loader is None:
            continue
        if callable(loader):
            return loader
        resolved = getattr(importlib.import_module(spec["module"]), str(loader), None)
        if callable(resolved):
            return resolved
        raise RunRefused(f"encode group {group!r}: group_loader {loader!r} is not a callable of {spec['module']}")
    convention = "load_" + re.sub(r"[^0-9a-zA-Z]+", "_", group).strip("_") + "_dual"
    for module_name in dict.fromkeys(s["module"] for s in specs):
        resolved = getattr(importlib.import_module(module_name), convention, None)
        if callable(resolved):
            return resolved
    raise RunRefused(f"encode group {group!r}: no group_loader and no {convention} in {[s['module'] for s in specs]}")


def load_specs(wrapper_modules=()) -> dict:
    from docrobust.retrieval import models as M

    modules = list(M.WRAPPER_MODULES) + [m for m in wrapper_modules if m not in M.WRAPPER_MODULES]
    return M.load_specs(modules)


def load_retrievers(rows: list[str], specs: dict, device: str) -> dict:
    """{row: retriever} for the selected result rows (encode groups share one encoder)."""
    from docrobust.retrieval import models as M

    for row in rows:
        if row not in specs:
            raise RunRefused(f"unknown model row {row!r}; known rows: {sorted(specs)}")
        if "engine" in specs[row]:
            raise RunRefused(f"{row} is an OCR pipeline (spec key 'engine'); the real-capture check needs a retriever "
                             "that embeds page images")
    rets: dict = {}
    groups: dict[str, list[str]] = {}
    for row in rows:
        g = specs[row].get("encode_group")
        if g:
            groups.setdefault(g, []).append(row)
    for g, members in groups.items():
        loader = _group_loader(g, [specs[r] for r in members])
        views = _call_supported(loader, device=device)
        for r in members:
            if r not in views:
                raise RunRefused(f"encode group {g!r} returned no view for {r!r}")
            rets[r] = views[r]
    for row in rows:
        if row not in rets:
            rets[row] = M.build_retriever(specs[row], device=device)
    for row in rows:
        want = M.expected_scoring(specs[row], specs[row].get("mode"))
        got = getattr(rets[row], "scoring", None)
        if got not in ("maxsim", "dot") or (want is not None and got != want):
            raise RunRefused(f"{row}: retriever scoring {got!r} does not match its spec ({want!r})")
    return rets


def model_revision(ret, spec: dict | None) -> str | None:
    return getattr(ret, "loaded_revision", None) or (spec or {}).get("revision")


# ----------------------------------------------------------------------------- items and chunks
def pool_items(pool_pages: list[str]) -> list[str]:
    return [f"pool|{p}" for p in pool_pages]


def capture_groups(component, gold_pages) -> list[list[str]]:
    groups = []
    for p in sorted(set(gold_pages)):
        caps = component.captures_of(p)
        if not caps:
            continue
        groups.append([f"fresh|{p}"] + [f"cap|{c['condition']}|{p}" for c in caps])
    return groups


def chunk_list(items: list[str], chunk_items: int) -> list[list[str]]:
    return [items[s:s + chunk_items] for s in range(0, len(items), chunk_items)]


def chunk_groups(groups: list[list[str]], chunk_items: int) -> list[list[str]]:
    """Runs of whole page groups with at most chunk_items items (a larger group is a chunk of its own)."""
    chunks: list[list[str]] = []
    cur: list[str] = []
    for g in groups:
        if cur and len(cur) + len(g) > chunk_items:
            chunks.append(cur)
            cur = []
        cur = cur + g
    if cur:
        chunks.append(cur)
    return chunks


def write_chunk(pdir: Path, idx: int, arrays: dict) -> None:
    pdir.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    final = pdir / f"chunk_{idx:05d}.npz"
    tmp = final.with_suffix(".npz.tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, final)


def read_pass(pdir: Path, rows=()):
    """(item ids, checksums, {row: (n_items x n_q) float32}) of one pass, in chunk order."""
    ids, cks, blocks = [], [], {r: [] for r in rows}
    for f in sorted(Path(pdir).glob("chunk_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            ids.extend(str(x) for x in z["item_ids"])
            cks.extend(str(x) for x in z["checksums"])
            for r in rows:
                blocks[r].append(np.asarray(z[f"scores__{r}"], dtype=np.float32))
    return ids, cks, {r: (np.vstack(b) if b else None) for r, b in blocks.items()}


# ----------------------------------------------------------------------------- provenance
def code_commit(root: Path | None = None) -> str:
    """git rev-parse HEAD, plus "+dirty" for tracked modifications only; "unknown" without git."""
    root = Path(root or repo_root())
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60)
        if head.returncode != 0 or not head.stdout.strip():
            return "unknown"
        st = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True, timeout=120)
        return head.stdout.strip() + ("+dirty" if st.returncode == 0 and st.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def versions() -> dict:
    import importlib.metadata as md

    out = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pillow", "torch", "transformers", "colpali-engine"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    try:
        import cv2

        out["opencv"] = cv2.__version__
    except Exception:  # noqa: BLE001
        out["opencv"] = None
    from docrobust.realcapture.pixels import diagnostics

    out["opencv_packages"] = diagnostics().get("opencv_packages")
    return out


def resolve_device(device: str | None, log=print) -> str:
    import torch

    if device in (None, "", "auto"):
        if torch.cuda.is_available():
            return "cuda"
        log("WARNING: CUDA is not available; embedding on the CPU (this is very slow for real models)")
        return "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RunRefused("--device cuda was given but CUDA is not available")
    if device not in ("cpu",) and not device.startswith("cuda"):
        raise RunRefused(f"--device must be cuda or cpu, got {device!r}")
    return device


# ----------------------------------------------------------------------------- the passes
class Embedder:
    """Runs the pool and capture passes of one component for one or more systems."""

    def __init__(self, comp_dir: Path, component, rets: dict, specs: dict, item_source, device: str, page_batch: int,
                 chunk_items: int, data_version: str, commit: str, query_batch: int = QUERY_BATCH, log=print):
        self.dir = Path(comp_dir)
        self.component = component
        self.rets = rets
        self.specs = specs
        self.items = item_source
        self.device = device
        self.page_batch = int(page_batch)
        self.chunk_items = int(chunk_items)
        self.query_batch = int(query_batch)
        self.data_version = data_version
        self.commit = commit
        self.log = log
        self.rows = sorted(rets)

    def identity(self) -> dict:
        return {"device": self.device, "page_batch": self.page_batch, "query_batch": self.query_batch,
                "chunk_items": self.chunk_items,
                "model_ids": {r: getattr(self.rets[r], "model_id", r) for r in self.rows},
                "revisions": {r: model_revision(self.rets[r], self.specs.get(r)) for r in self.rows}}

    def queries(self, qids: list[str], texts: list[str]) -> dict:
        import torch

        psha = payload_sha256(qids, texts)
        meta_p, pt = self.dir / "queries.json", self.dir / "queries.pt"
        if pt.is_file() and meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("payload_sha256") != psha or meta.get("rows") != self.rows:
                raise RunRefused(f"{pt}: stored query embeddings belong to another payload or other systems")
            return torch.load(pt)
        t0 = time.time()
        out = {r: self.rets[r].embed_queries(texts, batch_size=self.query_batch) for r in self.rows}
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = pt.with_name(pt.name + ".tmp")
        torch.save(out, tmp)
        os.replace(tmp, pt)
        write_json(meta_p, {"payload_sha256": psha, "n_queries": len(qids), "qids": qids, "rows": self.rows,
                            "query_batch": self.query_batch, "seconds": round(time.time() - t0, 3)})
        return out

    def run_pass(self, pass_name: str, chunks: list[list[str]], q_embs: dict, psha: str, budget: list[int],
                 max_items: int) -> bool:
        """Embed the missing chunks of one pass. Returns True when the pass is complete."""
        import torch
        from docrobust.realcapture.pixels import pixel_checksum
        from docrobust.retrieval.base import score_matrix

        pdir = self.dir / pass_name
        meta_p = pdir / "meta.json"
        ident = self.identity()
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            for key in ("payload_sha256", "data_version", "rows"):
                want = {"payload_sha256": psha, "data_version": self.data_version, "rows": self.rows}[key]
                if meta.get(key) != want:
                    raise RunRefused(f"{pdir}: resume refused, {key} differs from the earlier sessions")
            for s in meta["sessions"]:
                for key, want in ident.items():
                    if s.get(key) != want:
                        raise RunRefused(f"{pdir}: resume refused, {key} {s.get(key)!r} differs from {want!r}")
        else:
            meta = {"component": self.component.name, "pass": pass_name, "rows": self.rows, "payload_sha256": psha,
                    "data_version": self.data_version, "n_items_total": sum(len(c) for c in chunks),
                    "n_chunks": len(chunks), "sessions": []}
        todo = []
        for idx, chunk in enumerate(chunks):
            f = pdir / f"chunk_{idx:05d}.npz"
            if f.is_file():
                with np.load(f, allow_pickle=False) as z:
                    if [str(x) for x in z["item_ids"]] != chunk:
                        raise RunRefused(f"{f}: its items differ from the planned chunk (other chunk size?)")
                continue
            todo.append(idx)
        if not todo:
            meta["complete"] = True
            write_json(meta_p, meta)
            return True
        if max_items and budget[0] >= max_items:
            meta["complete"] = False
            write_json(meta_p, meta)
            return False
        session = {"started_utc": utc_now(), **ident,
                   "gpu_name": torch.cuda.get_device_name(0) if self.device.startswith("cuda") else None,
                   "maxsim_dtype": "float16" if self.device.startswith("cuda") else "float32",
                   "float32_matmul_precision": torch.get_float32_matmul_precision(), "versions": versions(),
                   "scoring": {r: self.rets[r].scoring for r in self.rows}, "code_commit": self.commit}
        meta["sessions"].append(session)
        write_json(meta_p, meta)
        t_start, n_done = time.time(), 0
        for idx in todo:
            if max_items and budget[0] >= max_items:
                break
            chunk = chunks[idx]
            t0 = time.time()
            imgs = [self.items.image(iid) for iid in chunk]
            t_img = time.time() - t0
            arrays = {"item_ids": np.array(chunk), "checksums": np.array([pixel_checksum(im) for im in imgs])}
            for r in self.rows:
                ret = self.rets[r]
                embs = ret.embed_pages(imgs, batch_size=self.page_batch)
                sc = score_matrix(q_embs[r], embs, ret.scoring, device=self.device).numpy()
                arrays[f"scores__{r}"] = np.ascontiguousarray(sc.T.astype(np.float32))
            del imgs
            write_chunk(pdir, idx, arrays)
            n_done += len(chunk)
            budget[0] += len(chunk)
            with (pdir / "timing.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps({"chunk": idx, "n": len(chunk), "seconds": round(time.time() - t0, 3),
                                     "image_seconds": round(t_img, 3), "utc": utc_now()}) + "\n")
        session.update({"finished_utc": utc_now(), "n_items": n_done, "seconds": round(time.time() - t_start, 3)})
        if self.device.startswith("cuda"):
            session["vram_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        complete = all((pdir / f"chunk_{i:05d}.npz").is_file() for i in range(len(chunks)))
        meta["complete"] = complete
        write_json(meta_p, meta)
        return complete
