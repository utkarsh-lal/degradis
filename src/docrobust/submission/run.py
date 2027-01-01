"""`degradis run`: get the clean pages, and for each condition make the damaged pages, run the model, delete the pages.

Every finished condition is kept, so the same command continues after a stop and adds parts to an earlier run.
"""
from __future__ import annotations

import dataclasses
import gc
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docrobust.submission import CORPORA, ROOT, board, condition, loaders, read_rows, run_folder

JPEG_QUALITY = 85  # the benchmark's pages are stored at this quality
MIN_FREE_GB = 4.0  # one condition of one page set takes at most about 2 GB, and two can exist at a time
LOOKALIKE_TAR = "lookalike/template_collapse_v1_1.b9d2966ed18f.tar"
TRIAL_PAGES = 8


def selection(args) -> list[tuple[str, str]]:
    """The (subset, condition) pairs the command line asks for, in running order."""
    bl = board()
    if args.subsets or args.conditions:  # own use: any page set, any condition
        subsets = args.subsets or bl.PARTS["hard"]
        unknown = [s for s in subsets if s not in bl.ALL_SUBSETS]
        unknown += [c for c in args.conditions or [] if c not in ("clean", bl.CLEAN_JPEG, *bl.CONDS)]
        if unknown:
            raise SystemExit(f"unknown: {', '.join(unknown)}\npage sets: {', '.join(bl.ALL_SUBSETS)}\n"
                             "conditions: clean, clean_jpeg:1 and <type>:<1-4> with the types " + ", ".join(bl.TYPES))
        out = []
        for s in subsets:
            part = next(p for p, members in bl.PARTS.items() if s in members)
            out += [(s, c) for c in dict.fromkeys(["clean", *(args.conditions or bl.needed(part, args.level))])]
        return out
    return [(s, c) for part in parts(args) if part != "real" for s in bl.PARTS[part] for c in bl.needed(part, args.level)]


def parts(args) -> list[str]:
    order = ("hard", "vidore", "lookalike", "real")
    return [p for p in order if p in args.parts or "all" in args.parts]


def get_clean_pages(subset: str) -> None:
    """Download the clean pages and questions of a page set, unless they are there."""
    folder = CORPORA / subset
    if any((folder / f"qrels.{e}").is_file() for e in ("json", "jsonl")):
        return
    print(f"{subset}: getting the clean pages (once) ...", flush=True)
    CORPORA.mkdir(parents=True, exist_ok=True)
    if subset == board().TC:
        from huggingface_hub import hf_hub_download

        with tarfile.open(hf_hub_download("utkarsh-lal/degradis", LOOKALIKE_TAR, repo_type="dataset")) as tar:
            tar.extractall(CORPORA, filter="data")
    else:
        code = subprocess.run([sys.executable, str(ROOT / "scripts" / "export_corpus.py"), "--subsets", subset,
                               "--out-root", str(CORPORA), "--skip-audit"]).returncode
        if code:
            raise SystemExit(f"{subset}: getting the clean pages failed (see above); run the same command again")


def load_pages(subset: str, trial: bool):
    from docrobust.retrieval.corpus import load_dataset_dir

    data = load_dataset_dir(CORPORA, subset)
    data.pages.sort(key=lambda p: p.path.name)  # the same order on every computer
    facts = board().ALL_SUBSETS[subset]
    if (len(data.pages), len(data.queries)) != (facts["n_docs"], facts["n_queries"]):
        raise SystemExit(f"{CORPORA / subset} holds {len(data.pages)} pages and {len(data.queries)} questions instead of "
                         f"{facts['n_docs']} and {facts['n_queries']}: the download is not complete. Delete that folder and "
                         "run the same command again.")
    if trial:
        keep = set()
        for q in sorted(data.qrels):
            if len(keep) < TRIAL_PAGES:
                keep |= set(data.qrels[q])
        qrels = {q: a for q, a in data.qrels.items() if set(a) <= keep}
        data = dataclasses.replace(data, pages=[p for p in data.pages if p.image_id in keep], qrels=qrels,
                                   queries={q: data.queries[q] for q in qrels})
    return data


def one_thread() -> None:
    """Each process that makes pages uses one core; the number of processes sets the load."""
    import cv2

    cv2.setNumThreads(1)


def make_pages(data, label: str, out: Path, workers: int) -> Path:
    from docrobust.calibration.table import load_page
    from docrobust.data.build import BuildConfig, build_shard

    name, _, level = label.partition(":")
    shutil.rmtree(out, ignore_errors=True)
    build_shard(data.subset_key, ((p.image_id, load_page(p.path)) for p in data.pages), [name], [int(level)], out,
                jpeg_quality=JPEG_QUALITY, max_workers=workers, worker_initializer=one_thread,
                config=BuildConfig(min_free_gb=MIN_FREE_GB))
    return out


class Watched:
    """Passes everything on to the model, keeps the vectors of the questions between conditions, and once a minute says how
    many of the `total` page images are done."""

    def __init__(self, model, total: int = 0) -> None:
        self._model, self._kept = model, {}
        self._total, self._done = total, 0
        self._started = self._said = time.time()

    def __getattr__(self, name):
        return getattr(self._model, name)

    def embed_queries(self, texts, batch_size=16):
        key = tuple(texts)
        if key not in self._kept:
            self._kept = {key: self._model.embed_queries(texts, batch_size=batch_size)}
        return self._kept[key]

    def embed_pages(self, images, batch_size=4):
        vectors = self._model.embed_pages(images, batch_size=batch_size)
        self._done, now = self._done + len(images), time.time()
        if self._total and now - self._said > 60:
            self._said, hours = now, (now - self._started) / self._done * (self._total - self._done) / 3600
            print(f"  {self._done:,} of {self._total:,} page images, about {hours:.1f} h left", flush=True)
        return vectors


def describe(args, todo, done) -> None:
    bl = board()
    images = sum(bl.ALL_SUBSETS[s]["n_docs"] for s, _ in todo)
    print(f"Selected: {', '.join(args.subsets) if args.subsets else ', '.join(parts(args))}; level: {args.level}")
    size = f"about {TRIAL_PAGES} pages each (trial)" if args.trial else f"{images:,} page images"
    print(f"To do: {len(todo)} runs of the model, {size}" + (f" ({done} runs are finished already)" if done else ""))
    if "real" in parts(args) and not args.subsets:
        print("  plus the real scans and photos: 4,619 images, an 11 GB download")
    print("Disk: the clean pages, and up to about 4 GB for the damaged pages being worked on. They are deleted as it goes.")


def run_benchmark(args, spec: dict, folder: Path, todo) -> None:
    from docrobust.retrieval.corpus import ShardSource
    from docrobust.retrieval.runner import evaluate

    model = loaders.build(spec, args.device, args.dtype)  # first, so that a problem shows at once
    for subset in dict.fromkeys(s for s, _ in todo):
        get_clean_pages(subset)
    model = Watched(model, 0 if args.trial else sum(board().ALL_SUBSETS[s]["n_docs"] for s, _ in todo))
    batch = args.batch_size or spec["batch_default"]
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(max(1, cores() - args.page_workers))
    os.environ["OMP_NUM_THREADS"] = "1"  # for the processes that make pages
    data = {}
    shutil.rmtree(folder / "pages", ignore_errors=True)  # left over from a stopped run

    def pages_for(i):
        """Damaged pages of run i, made while the model is still busy with run i-1."""
        subset, label = todo[i]
        if subset not in data:
            data[subset] = load_pages(subset, args.trial)
        return None if label == "clean" else make_pages(data[subset], label, folder / "pages" / str(i % 2), args.page_workers)

    with ThreadPoolExecutor(1) as maker:
        coming = maker.submit(pages_for, 0)
        for i, (subset, label) in enumerate(todo):
            pages = coming.result()
            if i + 1 < len(todo):
                coming = maker.submit(pages_for, i + 1)
            result = evaluate(data[subset], model, [condition(label)], matrices_dir=folder / "matrices", results_path=None,
                              batch_size=batch, shard_source=ShardSource(pages, subset) if pages else None).results[0]
            with open(folder / "results.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(result.row, ensure_ascii=False) + "\n")
            if pages:
                shutil.rmtree(pages, ignore_errors=True)
            print(f"[{i + 1}/{len(todo)}] {subset} {label}: nDCG@5 {result.row['metrics']['ndcg@5']:.3f}", flush=True)
    shutil.rmtree(folder / "pages", ignore_errors=True)


def run_real(args, folder: Path) -> int:
    """The real scans and photos, through the tool made for them (docrobust.realcapture)."""
    from docrobust.realcapture.cli import main as realcapture

    row = next(iter(loaders.MODEL_SPECS))
    smoke = ["--set", "smoke"] if args.trial else []
    code = realcapture(["fetch", "--components", "C1", "--accept-terms", *smoke])
    if code:
        return code
    return realcapture(["run", "--model", row, "--wrapper-modules", loaders.__name__, "--components", "C1", "--work",
                        str(folder / "real"), *smoke, *(["--device", args.device] if args.device else []),
                        *(["--page-batch", str(args.batch_size)] if args.batch_size else [])])


def main(args) -> int:
    folder = run_folder(args.model, args.trial)
    os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))  # the usual place, said aloud
    have = read_rows(folder)
    wanted = selection(args)
    todo = [cell for cell in wanted if cell not in have]
    describe(args, todo, len(wanted) - len(todo))
    if args.plan:
        return 0
    real = "real" in parts(args) and not args.subsets and not args.conditions
    if real and not args.accept_terms:  # said before hours of work, not after
        from docrobust.realcapture.cli import main as realcapture

        realcapture(["fetch", "--components", "C1"])  # without the acceptance it only prints the terms
        print("If you accept these terms, run the same command with --accept-terms. Nothing was started.")
        return 2
    about = folder / "run.json"
    before = json.loads(about.read_text(encoding="utf-8")) if about.is_file() else {}
    spec, used = loaders.resolve(args.model, args.loader, args.file, args.revision or before.get("revision"),
                                 args.trust_remote_code)
    now = {"model": args.model, "model_id": spec["model_id"], "revision": spec["revision"], "loader": used}
    if before and any(before[k] != v for k, v in now.items()):
        raise SystemExit(f"{folder} holds a run with other settings:\n  {before}\n  now: {now}\nDelete that folder to start again.")
    folder.mkdir(parents=True, exist_ok=True)
    about.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8")
    if args.file:
        shutil.copyfile(args.file, folder / "model_code.py")
    print(f"Model: {spec['model_id']}, commit {spec['revision']}, loaded with: {used}")
    if todo:
        run_benchmark(args, spec, folder, todo)
        gc.collect()
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            sys.modules["torch"].cuda.empty_cache()
    if real:
        code = run_real(args, folder)
        if code:
            return code
    if args.trial:
        print(f"The trial worked. It used {TRIAL_PAGES} pages or a few more per page set, so its scores mean nothing. "
              "Run the same command without --try.")
    else:
        from docrobust.submission.submit import status

        print("\n".join(status(folder)))
    return 0


def cores() -> int:
    """Processor cores this program may use. A rented machine often shows many more than it grants."""
    n = os.cpu_count() or 2
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        n = min(n, max(1, int(quota) // int(period)))
    except (OSError, ValueError):  # not a container, or no limit
        pass
    return n


def page_workers() -> int:
    return max(1, min(8, cores() // 2))

