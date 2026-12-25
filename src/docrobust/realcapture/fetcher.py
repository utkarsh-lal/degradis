"""Pinned, SHA-256-checked downloads of the upstream files of the real-capture check.

Nothing is redistributed by Degradis: every image and annotation file is fetched from its own Hugging Face dataset
at the pinned revision and checked against the SHA-256 recorded in realcapture/c*/files.jsonl.

Storage is by content: <data-root>/<source>/<sha256[:2]>/<sha256><lower-case suffix>, so long or unusual page ids
never become paths. Named terms files go to <data-root>/<source>/terms/<name>.

OmniDocBench, Real5-OmniDocBench and the single PureDocBench files (annotations, terms): one anonymous GET of
https://huggingface.co/datasets/<repo>/resolve/<revision>/<path> per file. HF_TOKEN is used only after a 401 or 403
and is never printed or stored. 429 and 5xx answers are retried after Retry-After (or an exponential backoff), at
most 8 attempts. Each file goes to <dest>.part, is hashed, then moved into place; a hash mismatch is retried once.
Files already present with the right hash are kept, so a fetch can be restarted.

PureDocBench images live in one tar archive split into 10 parts. The parts are fetched with
huggingface_hub.hf_hub_download (which resumes), each part is hash-checked, and one streaming pass reads the
concatenated parts through a hashing reader into tarfile (stream mode): only the members named in c2/files.jsonl are
written, each to its content-addressed path with its own hash check. Member names never become paths and extractall
is never used. The whole-archive hash and size must match pins.json, otherwise the extracted members are deleted.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote

HF_RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
MAX_ATTEMPTS = 8
CHUNK = 1 << 20

TERMS = {
    "omnidocbench": ("OmniDocBench (opendatalab/OmniDocBench): its card states that the dataset \"is for research "
                     "purposes only and not for commercial use\". The page images also stay subject to the terms of "
                     "the original documents."),
    "real5": ("Real5-OmniDocBench (PaddlePaddle/Real5-OmniDocBench): card licence Apache-2.0. Its captures show "
              "OmniDocBench pages, so the OmniDocBench terms apply to them as well."),
    "puredocbench": ("PureDocBench (zhihengli-casia/puredocbench): CC BY 4.0. Give credit, link the licence and "
                     "indicate changes."),
}


class FetchError(RuntimeError):
    """A download failed or a file does not match its pin (exit code 4)."""


def content_path(data_root, row: dict) -> Path:
    """Where a files.jsonl row is stored: by content, or by name for a terms file."""
    name = row.get("path") or row.get("member")
    if row.get("role") == "terms":
        return Path(data_root) / row["source"] / "terms" / PurePosixPath(name).name
    return Path(data_root) / row["source"] / row["sha256"][:2] / (row["sha256"] + PurePosixPath(name).suffix.lower())


def hf_url(repo_id: str, revision: str, path: str) -> str:
    return HF_RESOLVE.format(repo=repo_id, rev=revision, path=quote(path, safe="/"))


def file_ok(path: Path, sha256: str, size: int | None = None) -> bool:
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest() == sha256


def safe_member(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name


class _HashingConcat:
    """A read-only stream over several files in order, hashing every byte it hands out."""

    def __init__(self, paths):
        self._paths = list(paths)
        self._fh = None
        self.sha = hashlib.sha256()
        self.n = 0

    def read(self, size: int = -1) -> bytes:
        out = bytearray()
        while size < 0 or len(out) < size:
            if self._fh is None:
                if not self._paths:
                    break
                self._fh = open(self._paths.pop(0), "rb")
            want = CHUNK if size < 0 else size - len(out)
            b = self._fh.read(want)
            if not b:
                self._fh.close()
                self._fh = None
                continue
            out += b
        data = bytes(out)
        self.sha.update(data)
        self.n += len(data)
        return data

    def drain(self) -> None:
        while self.read(CHUNK):
            pass

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class Fetcher:
    """Downloads into a content-addressed data root. ``session`` (requests-like, with .get) and ``sleep`` can be
    replaced in tests; ``part_getter(name, dest_dir) -> Path`` replaces hf_hub_download for archive parts."""

    def __init__(self, data_root, pins: dict, session=None, sleep=time.sleep, log=print, part_getter=None):
        self.data_root = Path(data_root)
        self.pins = pins
        self._session = session
        self.sleep = sleep
        self.log = log
        self.part_getter = part_getter
        self.downloaded_bytes = 0

    @property
    def session(self):
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    def source_pin(self, source: str) -> dict:
        return self.pins["sources"][source]

    # -- single files
    def fetch_file(self, row: dict) -> Path:
        dest = content_path(self.data_root, row)
        if file_ok(dest, row["sha256"], row.get("size")):
            return dest
        if "path" not in row:
            raise FetchError(f"{row['key']} is an archive member; fetch it with the archive")
        pin = self.source_pin(row["source"])
        url = hf_url(pin["repo_id"], pin["revision"], row["path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in (1, 2):
            got, size = self._download(url, dest)
            if got == row["sha256"] and (row.get("size") is None or size == row["size"]):
                os.replace(dest.with_name(dest.name + ".part"), dest)
                return dest
            self.log(f"  hash mismatch for {row['key']} (attempt {attempt})")
        dest.with_name(dest.name + ".part").unlink(missing_ok=True)
        raise FetchError(f"{row['key']}: downloaded bytes do not match the pinned SHA-256 (twice)")

    def _download(self, url: str, dest: Path) -> tuple[str, int]:
        part = dest.with_name(dest.name + ".part")
        headers: dict = {}
        used_token = False
        for attempt in range(1, MAX_ATTEMPTS + 1):
            resp = self.session.get(url, stream=True, timeout=60, headers=headers)
            status = getattr(resp, "status_code", 200)
            if status in (401, 403) and not used_token and os.environ.get("HF_TOKEN"):
                headers = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}
                used_token = True
                _close(resp)
                continue
            if status == 429 or status >= 500:
                wait = _retry_after(resp, attempt)
                _close(resp)
                if attempt == MAX_ATTEMPTS:
                    break
                self.log(f"  HTTP {status}; retrying in {wait:.0f} s")
                self.sleep(wait)
                continue
            if status != 200:
                _close(resp)
                raise FetchError(f"HTTP {status} for {url}")
            h = hashlib.sha256()
            n = 0
            with part.open("wb") as fh:
                for b in resp.iter_content(CHUNK):
                    if b:
                        fh.write(b)
                        h.update(b)
                        n += len(b)
            _close(resp)
            self.downloaded_bytes += n
            return h.hexdigest(), n
        raise FetchError(f"giving up on {url} after {MAX_ATTEMPTS} attempts")

    # -- the PureDocBench archive
    def fetch_archive_members(self, rows: list[dict], keep_parts: bool = False) -> list[Path]:
        wanted = {}
        for r in rows:
            if not safe_member(r["member"]):
                raise FetchError(f"unsafe member name {r['member']!r}")
            wanted[r["member"]] = r
        todo = {m: r for m, r in wanted.items() if not file_ok(content_path(self.data_root, r), r["sha256"], r["size"])}
        if not todo:
            return [content_path(self.data_root, r) for r in rows]
        arch = self.source_pin("puredocbench")["archive"]
        parts_dir = self.data_root / "puredocbench" / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        part_paths = []
        for p in arch["parts"]:
            path = parts_dir / p["name"]
            if not file_ok(path, p["sha256"], p["bytes"]):
                path = Path(self._get_part(p["name"], parts_dir))
                if not file_ok(path, p["sha256"], p["bytes"]):
                    raise FetchError(f"archive part {p['name']} does not match its pinned SHA-256")
            part_paths.append(path)
        written: list[Path] = []
        reader = _HashingConcat(part_paths)
        try:
            with tarfile.open(fileobj=reader, mode="r|") as tf:
                for m in tf:
                    r = todo.get(m.name)
                    if r is None:
                        continue
                    if not m.isfile():
                        raise FetchError(f"archive member {m.name!r} is not a regular file")
                    dest = content_path(self.data_root, r)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    part = dest.with_name(dest.name + ".part")
                    h = hashlib.sha256()
                    n = 0
                    src = tf.extractfile(m)
                    with part.open("wb") as fh:
                        for b in iter(lambda: src.read(CHUNK), b""):
                            fh.write(b)
                            h.update(b)
                            n += len(b)
                    if h.hexdigest() != r["sha256"] or n != r["size"]:
                        part.unlink(missing_ok=True)
                        raise FetchError(f"archive member {m.name!r} does not match its pinned SHA-256")
                    os.replace(part, dest)
                    written.append(dest)
            reader.drain()
        except (tarfile.TarError, OSError) as exc:
            _remove(written)
            raise FetchError(f"archive could not be read: {type(exc).__name__}: {exc}") from exc
        except FetchError:
            _remove(written)
            raise
        finally:
            reader.close()
        if reader.sha.hexdigest() != arch["sha256"] or reader.n != arch["bytes"]:
            _remove(written)
            raise FetchError("the reassembled archive does not match its pinned SHA-256 and size; members deleted")
        missing = [m for m, r in todo.items() if not content_path(self.data_root, r).is_file()]
        if missing:
            _remove(written)
            raise FetchError(f"{len(missing)} members not found in the archive, e.g. {missing[0]!r}")
        if not keep_parts:
            for p in part_paths:
                p.unlink(missing_ok=True)
        return [content_path(self.data_root, r) for r in rows]

    def _get_part(self, name: str, parts_dir: Path) -> Path:
        if self.part_getter is not None:
            return self.part_getter(name, parts_dir)
        from huggingface_hub import hf_hub_download

        pin = self.source_pin("puredocbench")
        return Path(hf_hub_download(pin["repo_id"], filename=name, repo_type="dataset", revision=pin["revision"],
                                    local_dir=str(parts_dir)))


def _retry_after(resp, attempt: int) -> float:
    try:
        return max(0.0, float(resp.headers.get("Retry-After")))
    except (TypeError, ValueError, AttributeError):
        return float(min(2 ** attempt, 120))


def _close(resp) -> None:
    close = getattr(resp, "close", None)
    if callable(close):
        close()


def _remove(paths) -> None:
    for p in paths:
        Path(p).unlink(missing_ok=True)


def free_bytes(path) -> int:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(p).free
