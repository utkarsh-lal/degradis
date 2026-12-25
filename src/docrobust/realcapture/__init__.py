"""The real-capture check of Degradis: run any harness retriever on real photographs and scans of documents.

The check uses two public collections made by others: Real5-OmniDocBench (component C1: 3,105 scans and phone photos
of 621 English OmniDocBench pages) and PureDocBench (component C2: 441 real-degraded captures of Latin-script
pages). Nothing is redistributed: ``fetch`` downloads the pinned upstream files, every capture is rebuilt from its
recorded preparation factors and checked by pixel checksum, and the retriever's real-capture robustness R (the share
of clean nDCG@5 kept when only the answering page is replaced by its capture) is computed by the same swap and
totals as the paper, then compared with the stored scores of the paper's 12 visual systems.

Entry points: ``python scripts/run_realcapture.py <command>`` or ``python -m docrobust.realcapture <command>``.
The data folder is ``realcapture/`` at the repository root; ``realcapture/README.md`` explains the steps.

This module imports nothing heavy; torch is imported only by the commands that embed.
"""
from __future__ import annotations

from pathlib import Path

PROTOCOL = "degradis-realcapture-1"
COMPONENTS = ("C1", "C2")
CONDITIONS = {"C1": ("scanning", "warping", "screen", "illumination", "skew"),
              "C2": ("phone_of_print", "phone_of_photocopy", "phone_of_monitor", "screenshot_compressed")}
MEAN_CONDITIONS = {"C1": CONDITIONS["C1"], "C2": ("phone_of_print", "phone_of_photocopy", "phone_of_monitor")}
REPORTED_ONLY = {"C1": (), "C2": ("screenshot_compressed",)}
QUERY_BATCH = 16
REFERENCE_QUERY_SET = "primary"


def repo_root() -> Path:
    """The checkout this package lives in (src/docrobust/realcapture/__init__.py -> the repository root)."""
    return Path(__file__).resolve().parents[3]


def default_data_dir() -> Path:
    return repo_root() / "realcapture"


def default_data_root() -> Path:
    return repo_root() / "data_cache" / "realcapture" / "upstream"


def default_work() -> Path:
    return repo_root() / "data_cache" / "realcapture" / "runs"


def default_verify_dir() -> Path:
    return repo_root() / "data_cache" / "realcapture" / "verify"


__all__ = ["PROTOCOL", "COMPONENTS", "CONDITIONS", "MEAN_CONDITIONS", "REPORTED_ONLY", "QUERY_BATCH",
           "REFERENCE_QUERY_SET", "repo_root", "default_data_dir", "default_data_root", "default_work",
           "default_verify_dir"]
