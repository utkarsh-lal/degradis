"""The `degradis` command: run a model on the benchmark, enter it on the leaderboard, re-check an entry."""
from __future__ import annotations

import argparse
import sys

from docrobust.submission import loaders


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="degradis", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    def model_options(p):
        p.add_argument("--device", help="cuda, cpu, ... (default: chosen by the loader)")
        p.add_argument("--dtype", help="number format, e.g. bfloat16 or float32 (default: chosen by the loader)")
        p.add_argument("--batch-size", type=int, help="pages read at a time")
        p.add_argument("--trust-remote-code", action="store_true", help="let Sentence Transformers run the code on the model's page")

    r = sub.add_parser("run", help="run a model on the benchmark")
    r.add_argument("--model", required=True, help="Hugging Face name, e.g. org/my-model")
    r.add_argument("--parts", nargs="+", default=["hard"], choices=["hard", "vidore", "lookalike", "real", "all"],
                   help="hard: the hard set, which the leaderboard needs (default); vidore: the ten subsets of ViDoRe V1; "
                        "lookalike: the look-alike pages; real: real scans and photos; all: everything")
    r.add_argument("--level", default="main", choices=["main", "reduced", "full"],
                   help="main: clean pages and the seven heavy conditions (default); reduced: levels 2 and 4 of all 12 damage "
                        "types; full: all 48 conditions")
    r.add_argument("--subsets", nargs="+", help="for your own use: only these page sets")
    r.add_argument("--conditions", nargs="+", help="for your own use: only these conditions, e.g. motion_blur:4")
    r.add_argument("--try", dest="trial", action="store_true", help="a few pages only, to see whether the model works")
    r.add_argument("--plan", action="store_true", help="only show how much there is to do")
    r.add_argument("--loader", default="auto", choices=loaders.LOADERS, help="how to load the model (default: the first that fits)")
    r.add_argument("--file", help="your own Python file with the model (see examples/quickstart_retriever.py)")
    r.add_argument("--revision", help="commit of the model (default: the newest, or the one MTEB uses)")
    r.add_argument("--accept-terms", action="store_true", help="accept the terms of the real scans and photos")
    r.add_argument("--page-workers", type=int, help="processor cores that make damaged pages")
    model_options(r)

    s = sub.add_parser("submit", help="enter a finished run on the leaderboard")
    s.add_argument("--model", required=True)
    for name, text in (("name", "name on the leaderboard"), ("backbone", "the model it was built from"),
                       ("parameters", "parameters in billions"), ("license", "licence of the model"), ("url", "download page"),
                       ("paper-url", "paper or report"), ("submitted-by", "your name or team"), ("notes", "anything to know"),
                       ("slug", "folder name of the entry"), ("corruption-training-details", "if trained on damaged pages: which")):
        s.add_argument(f"--{name}", help=text)
    for name in ("hard-set-test-overlap", "vidore-v1-test-overlap", "corruption-augmented-training"):
        s.add_argument(f"--{name}", choices=["yes", "no", "unknown"])
    s.add_argument("--send", choices=["pull-request", "form", "none"],
                   help="pull-request: with GitHub's gh tool (default if you are logged in); form: in the browser; none: only check")
    s.add_argument("--yes", action="store_true", help="send without asking")

    c = sub.add_parser("recheck", help="test on a random sample whether an entry fits its model")
    c.add_argument("entry", help="name of the entry, or its folder")
    c.add_argument("--questions", type=int, default=20)
    c.add_argument("--seed", type=int, help="repeat an earlier sample")
    c.add_argument("--allow-code", action="store_true", help="run the Python code of the entry; read it first")
    model_options(c)
    return ap


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parser().parse_args(argv)
    if args.command == "run":
        from docrobust.submission import run

        args.page_workers = args.page_workers or run.page_workers()
        return run.main(args)
    if args.command == "submit":
        from docrobust.submission import submit

        return submit.main(args)
    from docrobust.submission import recheck

    return recheck.main(args)


if __name__ == "__main__":
    sys.exit(main())
