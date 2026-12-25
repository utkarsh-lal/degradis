#!/usr/bin/env python
"""The real-capture check of Degradis (thin script over docrobust.realcapture.cli).

    python scripts/run_realcapture.py plan
    python scripts/run_realcapture.py fetch --accept-terms [--components C1,C2] [--set smoke|pixel-sample|full]
    python scripts/run_realcapture.py verify-data | verify-reference | self-test
    python scripts/run_realcapture.py run --model ROW [--wrapper-modules M] [--extra-path DIR] [--device cuda]

See realcapture/README.md for the steps, the licences and what the checks prove.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import docrobust  # noqa: E402,F401  -- import before torch on Windows (repository rule)
from docrobust.realcapture.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
