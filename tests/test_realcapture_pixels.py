"""Pixels of the real-capture check: decoding, centre crop, the capture rebuild and its mismatch errors (CPU)."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from docrobust.realcapture import pixels as X


def _page(h: int = 60, w: int = 40, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_load_rgb_modes(tmp_path):
    rgb = _page()
    for mode in ("RGB", "RGBA", "P", "L"):
        p = tmp_path / f"m_{mode}.png"
        Image.fromarray(rgb).convert(mode).save(p)
        out = X.load_rgb(p)
        assert out.shape == (60, 40, 3) and out.dtype == np.uint8
        assert np.array_equal(out, np.asarray(Image.open(p).convert("RGB")))
    g16 = (np.arange(60 * 40, dtype=np.uint16).reshape(60, 40) * 20)
    p = tmp_path / "i16.png"
    Image.fromarray(g16).save(p)
    out = X.load_rgb(p)
    assert out.shape == (60, 40, 3) and out[0, 0, 0] == 0 and out[-1, -1, 0] == 255
    assert np.array_equal(out[..., 0], out[..., 2])


def test_load_rgb_applies_exif_orientation(tmp_path):
    img = Image.fromarray(_page(30, 50))
    exif = img.getexif()
    exif[0x0112] = 6                                     # rotate 90 degrees clockwise to display
    p = tmp_path / "o6.jpg"
    img.save(p, quality=95, exif=exif.tobytes())
    out = X.load_rgb(p)
    assert out.shape == (50, 30, 3)


def test_centre_crop_boxes():
    assert X.aspect_box(100, 200, 200, 100) is None                       # same aspect
    assert X.aspect_box(100, 200, 1000, 1000) == [50, 0, 150, 100]        # too wide: trim left/right
    assert X.aspect_box(300, 100, 100, 100) == [0, 100, 100, 200]         # too tall: trim top/bottom
    assert X.aspect_box(1000, 1004, 100, 100) is None                     # within 0.5 %
    assert X.aspect_box(1000, 1006, 100, 100) == [3, 0, 1003, 1000]       # just outside 0.5 %
    arr = _page(100, 200)
    out, box = X.center_crop_to_aspect(arr, (1000, 1000))
    assert out.shape[:2] == (100, 100) and np.array_equal(out, arr[:, 50:150])


def test_finalize_geometry_and_interpolation():
    arr = _page(120, 80)
    out, meta = X.finalize(arr, 1, 40, 60)               # a quarter turn makes it 80 x 120, then crop, then shrink
    assert out.shape == (60, 40, 3) and meta["rot_k"] == 1 and meta["interp"] == "INTER_AREA"
    assert meta["aspect_box"] is not None
    out, meta = X.finalize(arr, 0, 160, 240)             # enlarge -> INTER_LINEAR
    assert out.shape == (240, 160, 3) and meta["interp"] == "INTER_LINEAR" and meta["aspect_box"] is None
    out, meta = X.finalize(arr, 4, 80, 120, "none")
    assert np.array_equal(out, arr) and meta["rot_k"] == 0
    with pytest.raises(ValueError):
        X.finalize(arr, 0, 80, 120, "left")


def _capture_record(raw: np.ndarray, sheet, rot_k: int, W: int, H: int) -> dict:
    arr = raw if sheet is None else raw[sheet[1]:sheet[3], sheet[0]:sheet[2]]
    out, meta = X.finalize(arr, rot_k, W, H)
    return {"capture_id": "C1|skew|p.png", "prep": {"sheet_crop": sheet, "rot_k": rot_k, "width": W, "height": H,
                                                   "aspect_crop": "center"},
            "expect": {"raw_shape_hw": list(raw.shape[:2]), "aspect_box": meta["aspect_box"],
                       "resize_from": meta["resize_from"], "interp": meta["interp"]},
            "ingested_pixel_checksum": X.pixel_checksum(out)}


def test_rebuild_capture_and_its_mismatch_errors(tmp_path):
    raw = _page(90, 70, seed=3)
    p = tmp_path / "cap.png"
    Image.fromarray(raw).save(p)
    cap = _capture_record(raw, [5, 4, 65, 86], 3, 30, 40)
    img = X.rebuild_capture(cap, p)
    assert img.shape == (40, 30, 3) and X.pixel_checksum(img) == cap["ingested_pixel_checksum"]
    with pytest.raises(X.DecodeMismatch):
        X.rebuild_capture({**cap, "expect": {**cap["expect"], "raw_shape_hw": [91, 70]}}, p)
    with pytest.raises(X.GeometryMismatch):
        X.rebuild_capture({**cap, "expect": {**cap["expect"], "resize_from": [1, 1]}}, p)
    with pytest.raises(X.PixelMismatch):
        X.rebuild_capture({**cap, "ingested_pixel_checksum": "0" * 64}, p)
    loose = X.rebuild_capture({**cap, "ingested_pixel_checksum": "0" * 64}, p, check=False)
    assert np.array_equal(loose, img)


def test_checksum_is_the_corruption_package_checksum():
    from docrobust.corruptions import pixel_checksum

    a = _page()
    assert X.pixel_checksum(a) == pixel_checksum(a)


def test_mismatch_diagnostics_are_filled(tmp_path):
    d = X.diagnostics()
    for key in ("system", "machine", "python", "numpy", "pillow", "opencv", "avx2", "avx512f", "opencv_packages"):
        assert key in d, key
    assert isinstance(d["opencv_packages"], dict)


def test_pixel_item_source_checks_and_allows_mismatch(tmp_path):
    from docrobust.realcapture.fetcher import content_path

    raw = _page(50, 50, seed=9)
    buf = io.BytesIO()
    Image.fromarray(raw).save(buf, format="PNG")
    data = buf.getvalue()
    import hashlib

    sha = hashlib.sha256(data).hexdigest()
    row = {"key": "omnidocbench:images/p.png", "source": "omnidocbench", "path": "images/p.png", "sha256": sha,
           "size": len(data), "role": "clean"}
    dest = content_path(tmp_path, row)
    dest.parent.mkdir(parents=True)
    dest.write_bytes(data)

    class Comp:
        files = {row["key"]: row}

        def page(self, pid):
            return {"page_id": pid, "file": row["key"], "clean_pixel_checksum": checksum}

    checksum = X.pixel_checksum(raw)
    src = X.PixelItemSource(Comp(), tmp_path)
    assert np.array_equal(src.image("pool|p.png"), raw)
    checksum = "f" * 64
    with pytest.raises(X.PixelMismatch):
        src.image("fresh|p.png")
    loose = X.PixelItemSource(Comp(), tmp_path, allow_mismatch=True)
    assert np.array_equal(loose.image("fresh|p.png"), raw) and len(loose.mismatches) == 1
