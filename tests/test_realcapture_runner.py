"""The real-capture runner end to end on a tiny synthetic track (CPU, no download, no real model).

The track is written in tmp_path: 6 pool pages (PNG and JPEG), 2 answering pages with 2 captures each, and one query
whose text carries a span rebuilt from a tiny annotation file. The model is the quickstart toy retriever, copied into
tmp_path under a unique module name and passed with --wrapper-modules and --extra-path.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tomllib
import uuid
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

# IMPORT-ORDER GUARD (see docrobust/retrieval/ocr_baselines.py): the augraphy/cv2 stack must be loaded before torch,
# or the process can crash on Windows; the run below imports the wrapper modules, which load that stack.
import docrobust.corruptions  # noqa: E402,F401

torch = pytest.importorskip("torch")

from docrobust.realcapture import cli  # noqa: E402
from docrobust.realcapture import pixels as X  # noqa: E402
from docrobust.realcapture.artifacts import compute_data_version, runner_hash  # noqa: E402
from docrobust.realcapture.fetcher import content_path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONDS = ("scanning", "warping", "screen", "illumination", "skew")
# per condition: (sheet-crop box or None, counter-clockwise quarter turns to undo, phone frame)
PREP = {"scanning": (None, 0, False), "warping": ([9, 7, 47, 57], 0, True), "screen": ([9, 7, 47, 57], 2, True),
        "illumination": (None, 0, True), "skew": (None, 1, True)}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _img(seed: int, h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.full((h, w, 3), 240, dtype=np.uint8)
    for _ in range(12):
        y, x = int(rng.integers(0, h - 8)), int(rng.integers(0, w - 12))
        a[y:y + int(rng.integers(3, 8)), x:x + int(rng.integers(5, 12))] = rng.integers(0, 120, 3)
    return a


def _encode(a: np.ndarray, fmt: str) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format=fmt, **({"quality": 90} if fmt == "JPEG" else {}))
    return buf.getvalue()


def _store(root: Path, row: dict, data: bytes) -> None:
    p = content_path(root, row)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def _jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))


def write_track(root: Path) -> tuple[Path, Path]:
    d, up = root / "realcapture", root / "upstream"
    pages, files, caps = [], [], []
    pids = ["a.png", "b.jpg", "c.png", "d.png", "e.jpg", "f.png"]
    eligible = {"b.jpg", "c.png"}
    for i, pid in enumerate(pids):
        a = _img(i, 48, 36)
        data = _encode(a, "JPEG" if pid.endswith(".jpg") else "PNG")
        row = {"key": f"omnidocbench:images/{pid}", "source": "omnidocbench", "path": f"images/{pid}",
               "sha256": _sha(data), "size": len(data), "role": "clean", "smoke": False, "pixel_sample": False}
        _store(up, row, data)
        files.append(row)
        decoded = X.load_rgb(content_path(up, row))
        pages.append({"page_id": pid, "file": row["key"], "eligible": pid in eligible, "excluded_reason": None,
                      "width": 36 if pid in eligible else None, "height": 48 if pid in eligible else None,
                      "clean_pixel_checksum": X.pixel_checksum(decoded)})
        if pid not in eligible:
            continue
        for j, cond in enumerate(CONDS):
            raw = np.full((70, 60, 3), 30, dtype=np.uint8)                  # a dark desk around the page
            raw[8:56, 10:46] = np.clip(decoded.astype(int) + 4 * j - 9, 0, 255)
            sheet, k, phone = PREP[cond]
            if k:
                raw = np.ascontiguousarray(np.rot90(raw, 4 - k))             # the capture shows the page turned
            rdata = _encode(raw, "PNG")
            path = f"Real5-OmniDocBench-{cond.title()}/{pid}"
            crow = {"key": f"real5:{path}", "source": "real5", "path": path, "sha256": _sha(rdata), "size": len(rdata),
                    "role": "capture", "smoke": False, "pixel_sample": False}
            _store(up, crow, rdata)
            files.append(crow)
            arr = raw if sheet is None else raw[sheet[1]:sheet[3], sheet[0]:sheet[2]]
            out, meta = X.finalize(arr, k, 36, 48)
            caps.append({"capture_id": f"C1|{cond}|{pid}", "page_id": pid, "condition": cond,
                         "upstream_condition": cond.title(), "phone_frame": phone, "file": crow["key"],
                         "prep": {"sheet_crop": sheet, "rot_k": k, "width": 36, "height": 48, "aspect_crop": "center"},
                         "expect": {"raw_shape_hw": list(raw.shape[:2]), "aspect_box": meta["aspect_box"],
                                    "resize_from": meta["resize_from"], "interp": meta["interp"]},
                         "ingested_pixel_checksum": X.pixel_checksum(out), "dcer": 0.1, "pixel_sample": False})
    ann = [{"page_info": {"image_path": "c.png"}, "layout_dets": [{"text": "Contact Dr. Ada Example about it"}]}]
    adata = json.dumps(ann).encode("utf-8")
    arow = {"key": "omnidocbench:OmniDocBench.json", "source": "omnidocbench", "path": "OmniDocBench.json",
            "sha256": _sha(adata), "size": len(adata), "role": "annotations", "smoke": True, "pixel_sample": False}
    _store(up, arow, adata)
    files.append(arow)
    queries = [
        {"qid": "c1p_000a", "qtype": "paraphrase", "gold_page": "b.jpg", "sets": ["alt_judge", "primary"],
         "text": "dark blocks on a light page"},
        {"qid": "c1p_000b", "qtype": "paraphrase", "gold_page": "b.jpg", "sets": ["alt_judge"],
         "text": "the second page of the set"},
        {"qid": "c1p_000c", "qtype": "paraphrase", "gold_page": "c.png", "sets": ["alt_judge", "primary"],
         "text": None, "text_parts": ["questions for ", 0, " please"],
         "rebuild": [{"file": arow["key"], "page": "c.png", "path": ["layout_dets", 0, "text"], "start": 8,
                      "end": 23}]},
        {"qid": "c1v_000d", "qtype": "value", "gold_page": "c.png", "sets": ["alt_judge", "primary"],
         "text": "which page has the widest block"},
    ]
    _jsonl(d / "c1" / "files.jsonl", sorted(files, key=lambda r: r["key"]))
    _jsonl(d / "c1" / "pages.jsonl", pages)
    _jsonl(d / "c1" / "captures.jsonl", sorted(caps, key=lambda c: c["capture_id"]))
    _jsonl(d / "c1" / "queries.jsonl", queries)
    _jsonl(d / "c1" / "qrels.jsonl", [{"qid": q["qid"], "page_id": q["gold_page"], "rel": 1} for q in queries])
    _jsonl(d / "c1" / "scores.jsonl", [])
    c2 = {"key": "puredocbench:x/p.png", "source": "puredocbench", "member": "x/p.png", "sha256": "0" * 64, "size": 1,
          "role": "clean", "smoke": False, "pixel_sample": False}
    _jsonl(d / "c2" / "files.jsonl", [c2])
    _jsonl(d / "c2" / "pages.jsonl", [{"page_id": "x/p", "file": c2["key"], "eligible": False, "excluded_reason": None,
                                       "width": None, "height": None, "clean_pixel_checksum": "0" * 64}])
    for name in ("captures", "queries", "qrels", "scores"):
        _jsonl(d / "c2" / f"{name}.jsonl", [])
    (d / "pins.json").write_text(json.dumps({"protocol": "degradis-realcapture-1", "sources": {}}), encoding="utf-8")
    dv = compute_data_version(d)
    man = {"protocol": "degradis-realcapture-1", "data_version": dv,
           "files": {p.relative_to(d).as_posix(): {"sha256": _sha(p.read_bytes()), "bytes": p.stat().st_size,
                                                    "license": "test"} for p in sorted(d.rglob("*.json*"))},
           "accepted_data_versions": [dv], "accepted_runner_hashes": [runner_hash()]}
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return d, up


def _listing(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): _sha(p.read_bytes()) for p in sorted(root.rglob("*")) if p.is_file()}


DETERMINISTIC = ("results.json", "per_query_C1.jsonl", "report.md", "realcapture_toy-grid.toml")


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    data_dir, root = write_track(tmp_path / "track")
    mods = tmp_path / "mods"
    mods.mkdir()
    name = f"rc_toy_{uuid.uuid4().hex[:10]}"
    shutil.copy(REPO / "examples" / "quickstart_retriever.py", mods / f"{name}.py")
    yield data_dir, root, mods, name
    sys.modules.pop(name, None)


def _args(data_dir, root, mods, name, work, *extra):
    return ["run", "--model", "toy-grid", "--wrapper-modules", name, "--extra-path", str(mods), "--device", "cpu",
            "--bootstrap", "200", "--components", "C1", "--data-dir", str(data_dir), "--data-root", str(root),
            "--work", str(work), *extra]


def test_run_end_to_end_is_deterministic_and_resumable(toy, tmp_path):
    data_dir, root, mods, name = toy
    before = {"data": _listing(data_dir), "root": _listing(root)}
    path_before = list(sys.path)
    w1 = tmp_path / "w1"
    assert cli.main(_args(data_dir, root, mods, name, w1)) == cli.OK
    assert sys.path == path_before                                     # --extra-path removed again
    run1 = w1 / "toy-grid"
    out1 = {f: (run1 / f).read_bytes() for f in DETERMINISTIC}
    res = json.loads(out1["results.json"])
    c1 = res["rows"]["toy-grid"]["components"]["C1"]
    assert c1["complete"] and c1["pixel_exact"] and c1["pixel_mismatches"] == 0
    assert c1["code_path_max_abs_diff"] <= 1e-9 and c1["device"] == "cpu" and c1["maxsim_dtype"] == "float32"
    prim = c1["query_sets"]["primary"]
    assert set(prim["per_condition"]) == set(CONDS) and prim["per_condition"]["skew"]["n_queries"] == 3
    assert prim["per_condition"]["scanning"]["n_pages"] == 2
    # a second run from scratch gives identical bytes
    w2 = tmp_path / "w2"
    assert cli.main(_args(data_dir, root, mods, name, w2)) == cli.OK
    assert {f: (w2 / "toy-grid" / f).read_bytes() for f in DETERMINISTIC} == out1
    # an interrupted run (--max-items 3) exits 3; the resumed run is identical
    w3 = tmp_path / "w3"
    assert cli.main(_args(data_dir, root, mods, name, w3, "--max-items", "3")) == cli.MORE
    assert not (w3 / "toy-grid" / "results.json").exists()
    assert cli.main(_args(data_dir, root, mods, name, w3, "--page-batch", "2")) == cli.REFUSED   # other batch
    assert cli.main(_args(data_dir, root, mods, name, w3)) == cli.OK
    assert {f: (w3 / "toy-grid" / f).read_bytes() for f in DETERMINISTIC} == out1
    for comp_pass in ("C1/pool", "C1/capture"):
        a = sorted((run1 / comp_pass).glob("chunk_*.npz"))
        b = sorted((w3 / "toy-grid" / comp_pass).glob("chunk_*.npz"))
        assert [p.name for p in a] == [p.name for p in b]
        for pa, pb in zip(a, b):
            with np.load(pa) as za, np.load(pb) as zb:
                assert sorted(za.files) == sorted(zb.files)
                assert all(np.array_equal(za[k], zb[k]) for k in za.files)
    # score alone recomputes the same outputs; compare and toml print them
    assert cli.main(["score", "--model", "toy-grid", "--data-dir", str(data_dir), "--work", str(w1),
                     "--bootstrap", "200"]) == cli.OK
    assert {f: (run1 / f).read_bytes() for f in DETERMINISTIC} == out1
    for cmd in ("compare", "toml"):
        assert cli.main([cmd, "--model", "toy-grid", "--data-dir", str(data_dir), "--work", str(w1)]) == cli.OK
    # only the work folders were written
    assert {"data": _listing(data_dir), "root": _listing(root)} == before


@pytest.fixture
def toml_block(toy, tmp_path) -> dict:
    data_dir, root, mods, name = toy
    w = tmp_path / "w"
    assert cli.main(_args(data_dir, root, mods, name, w)) == cli.OK
    return tomllib.loads((w / "toy-grid" / "realcapture_toy-grid.toml").read_text(encoding="utf-8"))["realcapture"]


def test_toml_block_parses_and_is_well_formed(toml_block):
    rc = toml_block
    assert rc["protocol"] == "degradis-realcapture-1" and rc["query_set"] == "primary" and rc["mode"] == "paired"
    assert rc["device"] == "cpu" and rc["pixel_exact"] is True and rc["page_batch"] == 8 and rc["query_batch"] == 16
    assert rc["runner"] == runner_hash() and len(rc["data_version"]) == 16 and rc["model_revision"] == ""
    assert abs(rc["c1_mean"] - np.mean([rc[f"c1_{c}"] for c in CONDS])) <= 2e-6
    assert 0.0 <= rc["c1_clean_ndcg5"] <= 1.0 and rc["source"] and not any(k.startswith("c2_") for k in rc)


def test_toml_block_passes_the_leaderboard_check(toml_block):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"lb_{uuid.uuid4().hex[:8]}", REPO / "leaderboard" / "build_leaderboard.py")
    lb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lb)
    if not hasattr(lb, "check_realcapture"):
        pytest.skip("build_leaderboard.check_realcapture is added with the leaderboard step")
    problems: list[str] = []
    lb.check_realcapture(toml_block, {"revision": "", "results": "self-reported"}, "toy", problems)
    assert problems == []
