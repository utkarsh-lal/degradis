"""The shipped data folder (realcapture/): loading, validation, data version, runner hash, query sets, text rebuild.

Folder layout (every .json/.jsonl file is listed with its SHA-256, size and licence in manifest.json):

    pins.json                 upstream repositories and revisions, PureDocBench archive parts, pixel stack, counts
    manifest.json             file hashes, data_version, accepted data versions and runner hashes (append-only)
    c1/  c2/                  files.jsonl, pages.jsonl, captures.jsonl, queries.jsonl, qrels.jsonl, scores.jsonl,
                              reference.json, NOTICE.md

data_version = first 16 hex characters of sha256 over "<path>\\t<sha256>\\n" for the 11 corpus files (pins.json and
the files, pages, captures, queries and qrels of both components), sorted by path. The runner hash is the first 16 hex
characters of sha256 over, for each *.py file of this package sorted by name, the name, a newline and the file bytes
with CRLF turned into LF.

Some query texts carry spans removed for privacy. Such a row has "text": null, "text_parts" (strings and integer
indexes into "rebuild") and "rebuild" records that point into the pinned annotation file: for C1 a page record of
OmniDocBench.json (found by page_info.image_path), for C2 a member gt/<path> of the PureDocBench GT archive; then a
JSON path to a string and code-point offsets [start, end). The pinned file (checked by SHA-256) and the offsets fully
determine the text, so no hash of the removed text is published.
"""
from __future__ import annotations

import hashlib
import json
import math
import tarfile
from pathlib import Path

import numpy as np

from docrobust.realcapture import COMPONENTS, CONDITIONS, PROTOCOL, default_data_dir

CORPUS_NAMES = ("files", "pages", "captures", "queries", "qrels")
COMPONENT_FILES = CORPUS_NAMES + ("scores",)


class DataError(RuntimeError):
    """A shipped data file is missing, altered or inconsistent."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, bufsize: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def corpus_files() -> list[str]:
    return sorted(["pins.json"] + [f"{c.lower()}/{n}.jsonl" for c in COMPONENTS for n in CORPUS_NAMES])


def compute_data_version(data_dir) -> str:
    data_dir = Path(data_dir)
    text = "".join(f"{rel}\t{sha256_file(data_dir / rel)}\n" for rel in corpus_files())
    return sha256_bytes(text.encode("utf-8"))[:16]


def runner_hash(package_dir=None) -> str:
    package_dir = Path(package_dir) if package_dir else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(package_dir.glob("*.py"), key=lambda q: q.name):
        h.update(p.name.encode("utf-8") + b"\n" + p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def check_float16(x, what: str) -> float:
    if x is None or not isinstance(x, (int, float)) or not math.isfinite(x) or float(np.float16(x)) != x:
        raise DataError(f"{what}: {x!r} is not an exact float16 value")
    return float(x)


# ----------------------------------------------------------------------------- one component
class Component:
    """The shipped files of one component (C1 or C2)."""

    def __init__(self, name: str, data_dir: Path, load_scores: bool = False):
        self.name = name
        self.dir = Path(data_dir) / name.lower()
        self.conditions = CONDITIONS[name]
        self.files = {r["key"]: r for r in read_jsonl(self.dir / "files.jsonl")}
        self.pages = read_jsonl(self.dir / "pages.jsonl")
        self.pool = [p["page_id"] for p in self.pages]
        if self.pool != sorted(self.pool) or len(set(self.pool)) != len(self.pool):
            raise DataError(f"{name}: pages.jsonl is not sorted by page id or repeats a page")
        self.column = {p: j for j, p in enumerate(self.pool)}
        self._page = {p["page_id"]: p for p in self.pages}
        self.captures = read_jsonl(self.dir / "captures.jsonl")
        self._capture = {(c["condition"], c["page_id"]): c for c in self.captures}
        self.queries = read_jsonl(self.dir / "queries.jsonl")
        qids = [q["qid"] for q in self.queries]
        if qids != sorted(qids) or len(set(qids)) != len(qids):
            raise DataError(f"{name}: queries.jsonl is not sorted by qid or repeats a qid")
        self._query = {q["qid"]: q for q in self.queries}
        self.qrels = read_jsonl(self.dir / "qrels.jsonl")
        ref_p = self.dir / "reference.json"
        self.reference = load_json(ref_p) if ref_p.is_file() else None
        self._scores = None
        if load_scores:
            self.scores()
        self._validate()

    def _validate(self) -> None:
        for q in self.queries:
            if q["gold_page"] not in self._page:
                raise DataError(f"{q['qid']}: gold page outside the pool")
            if not self._page[q["gold_page"]]["eligible"]:
                raise DataError(f"{q['qid']}: gold page not eligible")
            if q["text"] is None:
                parts, rebuild = q.get("text_parts"), q.get("rebuild")
                if not parts or not rebuild or any(isinstance(p, int) and not 0 <= p < len(rebuild) for p in parts):
                    raise DataError(f"{q['qid']}: redacted text without valid text_parts/rebuild")
        gold = {q["qid"]: q["gold_page"] for q in self.queries}
        if {r["qid"]: r["page_id"] for r in self.qrels} != gold or any(r["rel"] != 1 for r in self.qrels):
            raise DataError(f"{self.name}: qrels.jsonl does not match queries.jsonl")
        for c in self.captures:
            if c["page_id"] not in self._page or c["file"] not in self.files:
                raise DataError(f"{c['capture_id']}: unknown page or file")
        for p in self.pages:
            if p["file"] not in self.files:
                raise DataError(f"{p['page_id']}: unknown file")

    def page(self, page_id: str) -> dict:
        return self._page[page_id]

    def query(self, qid: str) -> dict:
        return self._query[qid]

    def page_of_query(self, qid: str) -> str:
        return self._query[qid]["gold_page"]

    def query_sets_of(self, qid: str) -> set:
        return set(self._query[qid]["sets"])

    def expected_checksum(self, item_id: str) -> str:
        """The recorded pixel checksum of an embedding item (pool|, fresh|, cap|)."""
        kind, rest = item_id.split("|", 1)
        if kind in ("pool", "fresh"):
            return self._page[rest]["clean_pixel_checksum"]
        cond, pid = rest.split("|", 1)
        return self._capture[(cond, pid)]["ingested_pixel_checksum"]

    def smoke_pages(self) -> list[str]:
        """Pool pages whose clean file belongs to the smoke set (C1 only): answering pages and distractors."""
        return [p["page_id"] for p in self.pages if self.files[p["file"]].get("smoke")]

    def smoke_gold_pages(self) -> list[str]:
        """Smoke pages whose captures all belong to the smoke set: the answering pages of a smoke run."""
        smoke = set(self.smoke_pages())
        out = []
        for p in sorted(smoke):
            caps = self.captures_of(p)
            if caps and all(self.files[c["file"]].get("smoke") for c in caps):
                out.append(p)
        return out

    def capture(self, condition: str, page_id: str) -> dict:
        return self._capture[(condition, page_id)]

    def captures_of(self, page_id: str) -> list[dict]:
        return sorted((c for (cond, p), c in self._capture.items() if p == page_id), key=lambda c: c["condition"])

    def query_set(self, name: str) -> list[str]:
        return [q["qid"] for q in self.queries if name in q["sets"]]

    def annotation_file(self) -> dict:
        rows = [r for r in self.files.values() if r["role"] == "annotations"]
        if len(rows) != 1:
            raise DataError(f"{self.name}: expected one annotation file, found {len(rows)}")
        return rows[0]

    def scores(self) -> dict[str, list[dict]]:
        """row -> compact score rows in qid order, every value checked to be an exact float16."""
        if self._scores is None:
            out: dict[str, list[dict]] = {}
            qids = [q["qid"] for q in self.queries]
            gold = {q["qid"]: self.column[q["gold_page"]] for q in self.queries}
            for r in read_jsonl(self.dir / "scores.jsonl"):
                for key in ("clean", "fresh"):
                    if r[key] is not None:
                        check_float16(r[key], f"{r['row']}/{r['qid']} {key}")
                for c, v in r["capture"].items():
                    if v is not None:
                        check_float16(v, f"{r['row']}/{r['qid']} capture {c}")
                for v in r["competitor_scores"]:
                    check_float16(v, f"{r['row']}/{r['qid']} competitor")
                if r["gold"] != gold.get(r["qid"]) or r["gold"] in r["competitor_cols"]:
                    raise DataError(f"{r['row']}/{r['qid']}: gold column does not match queries.jsonl")
                if (r["competitor_cols"] != sorted(r["competitor_cols"])
                        or len(r["competitor_cols"]) < min(5, len(self.pool) - 1)
                        or len(r["competitor_cols"]) != len(r["competitor_scores"])):
                    raise DataError(f"{r['row']}/{r['qid']}: competitor columns must be ascending, at least 5")
                out.setdefault(r["row"], []).append(r)
            for row, rows in out.items():
                if [r["qid"] for r in rows] != qids:
                    raise DataError(f"{self.name}/{row}: scores do not cover the released queries in qid order")
            self._scores = out
        return self._scores


# ----------------------------------------------------------------------------- the whole folder
class Track:
    """realcapture/: pins, manifest and both components, checked against manifest.json."""

    def __init__(self, data_dir=None, components=COMPONENTS, verify: bool = True, load_scores: bool = False):
        self.dir = Path(data_dir) if data_dir else default_data_dir()
        if not (self.dir / "manifest.json").is_file():
            raise DataError(f"no realcapture data folder at {self.dir} (manifest.json missing)")
        self.manifest = load_json(self.dir / "manifest.json")
        self.pins = load_json(self.dir / "pins.json")
        if self.manifest.get("protocol") != PROTOCOL or self.pins.get("protocol") != PROTOCOL:
            raise DataError(f"protocol mismatch: expected {PROTOCOL}")
        if verify:
            self.verify_files()
        self.data_version = self.manifest["data_version"]
        self.components = {c: Component(c, self.dir, load_scores=load_scores) for c in components}

    def verify_files(self) -> None:
        for rel, rec in sorted(self.manifest["files"].items()):
            p = self.dir / rel
            if not p.is_file():
                raise DataError(f"{rel} is missing")
            data = p.read_bytes()
            if len(data) != rec["bytes"] or sha256_bytes(data) != rec["sha256"]:
                raise DataError(f"{rel} differs from manifest.json (bytes or SHA-256)")
        dv = compute_data_version(self.dir)
        if dv != self.manifest["data_version"]:
            raise DataError(f"data_version {dv} != manifest {self.manifest['data_version']}")
        if self.manifest["data_version"] not in self.manifest.get("accepted_data_versions", []):
            raise DataError("the current data_version is not in accepted_data_versions")

    def runner_accepted(self) -> bool:
        return runner_hash() in self.manifest.get("accepted_runner_hashes", [])


# ----------------------------------------------------------------------------- text rebuild
def _value_at(node, path):
    for step in path:
        node = node[step]
    return node


class AnnotationSource:
    """The pinned annotation file of one component, read in memory after its SHA-256 check."""

    def __init__(self, component: Component, path):
        row = component.annotation_file()
        self.component = component.name
        self.path = Path(path)
        if not self.path.is_file():
            raise DataError(f"{component.name}: annotation file {row['path']} not fetched ({self.path})")
        got = sha256_file(self.path)
        if got != row["sha256"]:
            raise DataError(f"{component.name}: annotation file differs from its pin ({got[:12]} != {row['sha256'][:12]})")
        self._records: dict[str, object] = {}
        if component.name == "C1":
            for rec in json.loads(self.path.read_text(encoding="utf-8")):
                self._records[rec["page_info"]["image_path"]] = rec
        else:
            with tarfile.open(self.path, "r:gz") as tf:
                for m in tf:
                    if m.isfile() and m.name.endswith(".json"):
                        self._records[m.name] = json.loads(tf.extractfile(m).read().decode("utf-8"))

    def resolve(self, rec: dict) -> str:
        locator = rec.get("page") if self.component == "C1" else rec.get("member")
        if locator not in self._records:
            raise DataError(f"{self.component}: annotation record {locator!r} not found")
        try:
            s = _value_at(self._records[locator], rec["path"])
        except (KeyError, IndexError, TypeError) as exc:
            raise DataError(f"{self.component}: bad annotation path {rec['path']}") from exc
        start, end = int(rec["start"]), int(rec["end"])
        if not isinstance(s, str) or not 0 <= start < end <= len(s):
            raise DataError(f"{self.component}: rebuild span out of range at {locator}")
        return s[start:end]


def query_text(q: dict, ann: AnnotationSource | None) -> str:
    if q["text"] is not None:
        return q["text"]
    if ann is None:
        raise DataError(f"{q['qid']}: the text needs the annotation file (fetch it first)")
    out = []
    for p in q["text_parts"]:
        out.append(p if isinstance(p, str) else ann.resolve(q["rebuild"][p]))
    return "".join(out)


def rebuild_texts(component: Component, ann: AnnotationSource | None) -> dict[str, str]:
    texts = {q["qid"]: query_text(q, ann) for q in component.queries}
    empty = [q for q, t in texts.items() if not t.strip()]
    if empty:
        raise DataError(f"{component.name}: empty query texts {empty[:3]}")
    return texts


def payload_sha256(qids: list[str], texts: list[str]) -> str:
    return sha256_bytes(("\n".join(qids) + "\n\n" + "\n".join(texts)).encode("utf-8"))
