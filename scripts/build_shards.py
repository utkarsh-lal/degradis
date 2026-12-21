"""Thin CLI over docrobust.data.build.build_shard for a local directory of pages.

Phase 1 scope: local images only; HF subset download/wiring is Phase 2. The
subset key seeds the canonical derive_seed scheme, so shard contents are
reproducible bit-for-bit.

Usage:
  python scripts/build_shards.py --pages-dir pages/ --subset docvqa --out-dir shards/

Before writing anything the builder checks the free space of the output drive: 40 GB by default
(BuildConfig.min_free_gb), sized for a full build. For a few conditions, lower it: one condition of one
subset is 0.05 to 1.7 GB, so --min-free-gb 2 is enough for one condition of any subset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

import docrobust.corruptions as corruptions_pkg  # registers the taxonomy
from docrobust.corruptions.base import N_SEVERITIES
from docrobust.calibration.table import _IMAGE_SUFFIXES, load_page


def iter_pages(pages_dir: Path):
    """The pages of a directory exactly as load_pages() gives them (sorted by file name, image_id = file stem, the
    same refusals), but read one at a time. load_pages() reads a whole subset first, which needs 30.7 GiB for the
    finance subset; the builder takes pages lazily and works in chunks, so memory now stays below 1 GiB.

    Every file's header is opened before the build starts, so an unreadable file still stops it before anything
    is written. Returns (number of pages, iterator of (image_id, page))."""
    root = Path(pages_dir)
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no images ({'/'.join(_IMAGE_SUFFIXES)}) in {root}")
    ids = [p.stem for p in paths]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate image ids (filename stems) in {root}")
    for p in paths:
        with Image.open(p) as im:
            im.size  # header only
    return len(paths), ((p.stem, load_page(p)) for p in paths)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages-dir", type=Path, required=True, help="directory of page images")
    parser.add_argument("--subset", required=True, help="subset key (dataset component of the per-image seed)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--corruptions", nargs="*", default=None, help="default: the 12 core types")
    parser.add_argument("--severities", nargs="*", type=int, default=None, help="default: 1..4")
    parser.add_argument("--jpeg-quality", type=int, default=90, help="encode quality (policy band: 85-90)")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--min-free-gb", type=float, default=None,
                        help="stop before writing anything if the output drive has less free space than this, "
                             "in GB (default: 40, sized for a full build; 2 is enough for one condition of any subset)")
    args = parser.parse_args(argv)
    if args.min_free_gb is not None and not args.min_free_gb >= 0:
        parser.error("--min-free-gb must be 0 or more")

    try:
        from docrobust.data.build import BuildConfig, InsufficientDiskSpaceError, build_shard
    except ImportError as exc:
        print(f"error: docrobust.data.build is not available yet ({exc}); shard building requires the data module")
        return 2

    n_pages, pages = iter_pages(args.pages_dir)
    corruption_names = args.corruptions if args.corruptions is not None else corruptions_pkg.core_names()
    severities = args.severities if args.severities is not None else list(range(1, N_SEVERITIES + 1))
    # without --min-free-gb the builder keeps its own default (BuildConfig.min_free_gb), exactly as before
    guard = {} if args.min_free_gb is None else {"config": BuildConfig(min_free_gb=args.min_free_gb)}

    try:
        result = build_shard(
            subset_key=args.subset,
            images=pages,
            corruptions=corruption_names,
            severities=severities,
            out_dir=args.out_dir,
            jpeg_quality=args.jpeg_quality,
            max_workers=args.max_workers,
            **guard,
        )
    except InsufficientDiskSpaceError as exc:
        print(f"error: {exc}")
        print("hint: the default is sized for a full build; one condition needs at most about 2 GB, so for one "
              "condition add --min-free-gb 2")
        return 2
    except TypeError as exc:
        # Signature drift against the data module; surface it loudly rather than guessing.
        import inspect

        print(f"error: build_shard call failed: {exc}")
        print(f"actual signature: build_shard{inspect.signature(build_shard)}")
        return 2

    print(f"built shard for subset {args.subset!r} -> {args.out_dir} ({n_pages} pages, {len(corruption_names)} corruptions x {len(severities)} severities)")
    if result is not None:
        print(f"build_shard returned: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
