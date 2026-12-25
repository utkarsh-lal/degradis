"""Pixels of the real-capture check: decode pages, rebuild captures from their preparation factors, check checksums.

A capture is rebuilt exactly as it was prepared for the stored scores:

    load_rgb(raw file)                      PIL decode, EXIF transpose, RGB uint8 (16-bit gray scaled to 8 bits)
    -> sheet crop                           the recorded box, if any (the sheet detection is not re-run)
    -> rotation                             rot_k counter-clockwise quarter turns (the recorded decision)
    -> centre crop to the clean aspect      within 0.5 % of the aspect ratio nothing is cropped
    -> resize to the clean page's size      cv2.INTER_AREA when shrinking in both axes, else cv2.INTER_LINEAR

and the result must have the recorded pixel checksum (docrobust.corruptions.pixel_checksum: SHA-256 over the shape,
dtype and raw bytes). A mismatch is reported with platform diagnostics, so a decoder or resampling difference on a
new machine can be traced.
"""
from __future__ import annotations

import importlib.metadata as md
import platform
import sys
from pathlib import Path

import numpy as np


class PixelError(RuntimeError):
    """A rebuilt image differs from its record."""


class DecodeMismatch(PixelError):
    """The decoded raw capture has another shape than recorded (decoder or EXIF difference)."""


class GeometryMismatch(PixelError):
    """The crop box, the resize source or the interpolation differs from the record."""


class PixelMismatch(PixelError):
    """The rebuilt image's pixel checksum differs from the record."""


def pixel_checksum(img: np.ndarray) -> str:
    """SHA-256 over "<H>x<W>x<C>:<dtype>" and the raw bytes of an RGB uint8 image.

    The same function as docrobust.corruptions.pixel_checksum (a unit test asserts it), written out here so the
    runner never imports the corruption package (Augraphy, numba): on Windows, loading it after torch and OpenCV can
    crash the interpreter."""
    import hashlib

    if not isinstance(img, np.ndarray):
        raise TypeError(f"expected numpy array, got {type(img)}")
    if img.dtype != np.uint8:
        raise TypeError(f"expected uint8 image, got {img.dtype}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) RGB image, got shape {img.shape}")
    header = f"{img.shape[0]}x{img.shape[1]}x{img.shape[2]}:{img.dtype}".encode()
    return hashlib.sha256(header + np.ascontiguousarray(img).tobytes()).hexdigest()


def load_rgb(path) -> np.ndarray:
    """RGB uint8 with EXIF transpose; 16-bit and 32-bit gray images are scaled to 8 bits."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith("I;16") or im.mode == "I":
            a = np.asarray(im, dtype=np.float64)
            a = (255.0 * (a - a.min()) / max(1.0, float(a.max() - a.min()))).astype(np.uint8)
            return np.stack([a, a, a], axis=-1)
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def aspect_box(h: int, w: int, W: int, H: int):
    """The centre-crop box [x0, y0, x1, y1] of an (h, w) image for the target size (W, H), or None within 0.5 %."""
    target = W / H
    cur = w / h
    if abs(cur - target) / target < 0.005:
        return None
    if cur > target:
        new_w = int(round(h * target))
        x0 = (w - new_w) // 2
        return [x0, 0, x0 + new_w, h]
    new_h = int(round(w / target))
    y0 = (h - new_h) // 2
    return [0, y0, w, y0 + new_h]


def center_crop_to_aspect(arr: np.ndarray, target_wh: tuple[int, int]):
    """(cropped image, box or None): centre crop to the aspect ratio of target_wh = (W, H)."""
    H, W = arr.shape[:2]
    box = aspect_box(H, W, int(target_wh[0]), int(target_wh[1]))
    if box is None:
        return arr, None
    x0, y0, x1, y1 = box
    return arr[y0:y1, x0:x1], box


def finalize(arr: np.ndarray, k: int, W: int, H: int, aspect_crop: str = "center") -> tuple[np.ndarray, dict]:
    """Rotate by k counter-clockwise quarter turns, centre-crop to the clean aspect, resize to (W, H)."""
    import cv2

    k = int(k) % 4
    rot = np.ascontiguousarray(np.rot90(arr, k)) if k else arr
    box = None
    if aspect_crop == "center":
        rot, box = center_crop_to_aspect(rot, (W, H))
    elif aspect_crop != "none":
        raise ValueError(f"aspect_crop must be 'center' or 'none', got {aspect_crop!r}")
    rot = np.ascontiguousarray(rot)
    h_in, w_in = rot.shape[:2]
    interp = cv2.INTER_AREA if (w_in >= W and h_in >= H) else cv2.INTER_LINEAR
    out = cv2.resize(rot, (int(W), int(H)), interpolation=interp)
    return out, {"rot_k": k, "aspect_box": box, "resize_from": [int(w_in), int(h_in)],
                 "interp": "INTER_AREA" if interp == cv2.INTER_AREA else "INTER_LINEAR"}


def rebuild_from_raw(raw: np.ndarray, cap: dict, check: bool = True) -> np.ndarray:
    """Apply a captures.jsonl row's preparation to a decoded raw capture; check geometry and pixels."""
    prep, expect = cap["prep"], cap["expect"]
    cid = cap.get("capture_id", "?")
    if check and list(raw.shape[:2]) != list(expect["raw_shape_hw"]):
        raise DecodeMismatch(f"{cid}: decoded shape {list(raw.shape[:2])} != recorded {expect['raw_shape_hw']}")
    arr = raw
    if prep["sheet_crop"] is not None:
        x0, y0, x1, y1 = prep["sheet_crop"]
        arr = arr[y0:y1, x0:x1]
    out, meta = finalize(arr, prep["rot_k"], prep["width"], prep["height"], prep["aspect_crop"])
    if check:
        for key in ("aspect_box", "resize_from", "interp"):
            if meta[key] != expect[key]:
                raise GeometryMismatch(f"{cid}: {key} {meta[key]!r} != recorded {expect[key]!r}")
        got = pixel_checksum(out)
        if got != cap["ingested_pixel_checksum"]:
            raise PixelMismatch(f"{cid}: pixel checksum {got[:12]} != recorded {cap['ingested_pixel_checksum'][:12]}")
    return out


def rebuild_capture(cap: dict, raw_path, check: bool = True) -> np.ndarray:
    return rebuild_from_raw(load_rgb(raw_path), cap, check=check)


def clean_page(page: dict, path, check: bool = True) -> np.ndarray:
    img = load_rgb(path)
    if check:
        got = pixel_checksum(img)
        if got != page["clean_pixel_checksum"]:
            raise PixelMismatch(f"{page['page_id']}: clean pixel checksum {got[:12]} != recorded "
                                f"{page['clean_pixel_checksum'][:12]}")
    return img


def diagnostics() -> dict:
    """Platform facts that explain a pixel mismatch (decoder, resampler, CPU features)."""
    out = {"system": platform.system(), "machine": platform.machine(), "python": sys.version.split()[0]}
    try:
        out["numpy"] = np.__version__
        import PIL
        from PIL import features

        out["pillow"] = PIL.__version__
        out["libjpeg_turbo"] = features.version("libjpeg_turbo")
        out["jpg"] = features.version("jpg")
        out["zlib"] = features.version("zlib")
    except Exception as exc:  # noqa: BLE001 -- diagnostics never raise
        out["pillow_error"] = repr(exc)
    try:
        import cv2

        out["opencv"] = cv2.__version__
        # OpenCV feature ids (cvdef.h): CV_CPU_AVX2 = 11, CV_CPU_AVX_512F = 13; the Python module may not export them
        out["avx2"] = bool(cv2.checkHardwareSupport(getattr(cv2, "CPU_AVX2", 11)))
        out["avx512f"] = bool(cv2.checkHardwareSupport(getattr(cv2, "CPU_AVX_512F", 13)))
        out["opencv_cpu_features"] = cv2.getCPUFeaturesLine()
    except Exception as exc:  # noqa: BLE001
        out["opencv_error"] = repr(exc)
    pkgs = {}
    for name in ("opencv-python", "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless"):
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            continue
    out["opencv_packages"] = pkgs
    return out


class PixelItemSource:
    """Images of the embedding passes from the fetched upstream files, every one checked by its pixel checksum.

    item ids: "pool|<page>" and "fresh|<page>" (the clean page), "cap|<condition>|<page>" (a rebuilt capture).
    """

    def __init__(self, component, data_root: Path, allow_mismatch: bool = False):
        self.component = component
        self.data_root = Path(data_root)
        self.allow_mismatch = allow_mismatch
        self.mismatches: list[dict] = []

    def _path(self, file_key: str) -> Path:
        from docrobust.realcapture.fetcher import content_path

        row = self.component.files[file_key]
        return content_path(self.data_root, row)

    def image(self, item_id: str) -> np.ndarray:
        kind, rest = item_id.split("|", 1)
        if kind in ("pool", "fresh"):
            page = self.component.page(rest)
            return self._checked(item_id, lambda: clean_page(page, self._path(page["file"])),
                                 lambda: clean_page(page, self._path(page["file"]), check=False))
        if kind == "cap":
            cond, pid = rest.split("|", 1)
            cap = self.component.capture(cond, pid)
            return self._checked(item_id, lambda: rebuild_capture(cap, self._path(cap["file"])),
                                 lambda: rebuild_capture(cap, self._path(cap["file"]), check=False))
        raise ValueError(f"unknown item {item_id!r}")

    def _checked(self, item_id, strict, loose) -> np.ndarray:
        try:
            return strict()
        except PixelError as exc:
            if not self.allow_mismatch:
                raise
            self.mismatches.append({"item": item_id, "error": f"{type(exc).__name__}: {exc}"})
            return loose()
