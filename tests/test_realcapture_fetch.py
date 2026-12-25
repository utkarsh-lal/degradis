"""Downloads of the real-capture check: content-addressed storage, retries, hash checks, terms, archive streaming.

No network: requests.Session.get is patched to raise in every test, and the fetcher gets a fake session.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from docrobust.realcapture import cli
from docrobust.realcapture import fetcher as F


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests

    def boom(*a, **k):
        raise AssertionError("network use in a test")

    monkeypatch.setattr(requests.Session, "get", boom)
    monkeypatch.delenv("HF_TOKEN", raising=False)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Resp:
    def __init__(self, status=200, body=b"", headers=None):
        self.status_code = status
        self.headers = headers or {}
        self._body = body

    def iter_content(self, n):
        for i in range(0, len(self._body), 3):
            yield self._body[i:i + 3]

    def close(self):
        pass


class Session:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def get(self, url, stream=True, timeout=None, headers=None):
        self.calls.append((url, dict(headers or {})))
        return self.answers.pop(0)


PINS = {"sources": {"omnidocbench": {"repo_id": "opendatalab/OmniDocBench", "revision": "r" * 40},
                    "real5": {"repo_id": "PaddlePaddle/Real5-OmniDocBench", "revision": "s" * 40},
                    "puredocbench": {"repo_id": "zhihengli-casia/puredocbench", "revision": "t" * 40}}}


def _row(body: bytes, path="images/A b.PNG", source="omnidocbench", role="clean") -> dict:
    return {"key": f"{source}:{path}", "source": source, "path": path, "sha256": _sha(body), "size": len(body),
            "role": role}


def test_content_addressed_paths(tmp_path):
    body = b"page"
    r = _row(body)
    assert F.content_path(tmp_path, r) == tmp_path / "omnidocbench" / r["sha256"][:2] / (r["sha256"] + ".png")
    m = {"key": "puredocbench:x/y.JPG", "source": "puredocbench", "member": "x/y.JPG", "sha256": "ab" * 32, "size": 1,
         "role": "capture"}
    assert F.content_path(tmp_path, m).name == "ab" * 32 + ".jpg"
    t = _row(b"terms", path="DATASET_CARD.md", source="puredocbench", role="terms")
    assert F.content_path(tmp_path, t) == tmp_path / "puredocbench" / "terms" / "DATASET_CARD.md"
    assert F.hf_url("a/b", "c" * 40, "images/A b.PNG").endswith("/resolve/" + "c" * 40 + "/images/A%20b.PNG")
    assert F.safe_member("a/b.png") and not F.safe_member("../a.png") and not F.safe_member("/abs.png")


def test_get_resume_mismatch_retry_after_and_token(tmp_path, monkeypatch):
    body = b"the pinned bytes"
    r = _row(body)
    sleeps = []
    s = Session([Resp(429, headers={"Retry-After": "7"}), Resp(200, body)])
    f = F.Fetcher(tmp_path, PINS, session=s, sleep=sleeps.append, log=lambda m: None)
    p = f.fetch_file(r)
    assert p.read_bytes() == body and sleeps == [7.0] and len(s.calls) == 2
    assert not list(p.parent.glob("*.part"))
    s2 = Session([])                                         # present with the right hash: kept, no request
    assert F.Fetcher(tmp_path, PINS, session=s2).fetch_file(r) == p and s2.calls == []
    r2 = _row(b"other bytes", path="images/c.png")
    s3 = Session([Resp(200, b"wrong"), Resp(200, b"wrong again")])
    with pytest.raises(F.FetchError):
        F.Fetcher(tmp_path, PINS, session=s3, log=lambda m: None).fetch_file(r2)
    assert not F.content_path(tmp_path, r2).exists() and len(s3.calls) == 2
    monkeypatch.setenv("HF_TOKEN", "hf_" + "x" * 34)
    s4 = Session([Resp(401), Resp(200, b"other bytes")])
    F.Fetcher(tmp_path, PINS, session=s4, log=lambda m: None).fetch_file(r2)
    assert s4.calls[0][1] == {} and s4.calls[1][1]["Authorization"].startswith("Bearer ")
    s5 = Session([Resp(503)] * F.MAX_ATTEMPTS)
    r3 = _row(b"never", path="images/d.png")
    with pytest.raises(F.FetchError):
        F.Fetcher(tmp_path, PINS, session=s5, sleep=lambda x: None, log=lambda m: None).fetch_file(r3)


def _tar(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _archive(tmp_path, members):
    data = _tar(members)
    n = len(data) // 3
    chunks = [data[:n], data[n:2 * n], data[2 * n:]]
    src = tmp_path / "remote"
    src.mkdir()
    parts = []
    for i, c in enumerate(chunks):
        name = f"pdb_full.tar.part-{i:03d}"
        (src / name).write_bytes(c)
        parts.append({"name": name, "sha256": _sha(c), "bytes": len(c)})
    pins = json.loads(json.dumps(PINS))
    pins["sources"]["puredocbench"]["archive"] = {"root": "pdb", "sha256": _sha(data), "bytes": len(data),
                                                  "parts": parts}

    def getter(name, dest_dir):
        p = Path(dest_dir) / name
        p.write_bytes((src / name).read_bytes())
        return p
    return pins, getter


def _mrow(name: str, data: bytes) -> dict:
    return {"key": f"puredocbench:{name}", "source": "puredocbench", "member": name, "sha256": _sha(data),
            "size": len(data), "role": "clean"}


def test_archive_streaming_selective_extraction(tmp_path):
    members = {"pdb/images/clean/caf\u00e9 \u00fc.png": b"clean page", "pdb/images/real/b.png": b"capture",
               "../evil.txt": b"never written", "pdb/other.txt": b"skipped"}
    pins, getter = _archive(tmp_path, members)
    root = tmp_path / "root"
    f = F.Fetcher(root, pins, part_getter=getter, log=lambda m: None)
    rows = [_mrow("pdb/images/clean/caf\u00e9 \u00fc.png", b"clean page"), _mrow("pdb/images/real/b.png", b"capture")]
    paths = f.fetch_archive_members(rows)
    assert [p.read_bytes() for p in paths] == [b"clean page", b"capture"]
    written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert not any("evil" in w for w in written) and not (tmp_path / "evil.txt").exists()
    assert not list((root / "puredocbench" / "parts").glob("*.part-*"))     # parts deleted afterwards
    f2 = F.Fetcher(root, pins, part_getter=getter, log=lambda m: None)
    assert f2.fetch_archive_members(rows) == paths                          # already present: nothing to do


def test_archive_errors(tmp_path):
    members = {"pdb/a.png": b"aaa", "pdb/b.png": b"bbb"}
    pins, getter = _archive(tmp_path, members)
    with pytest.raises(F.FetchError):                                       # a member that is not in the archive
        F.Fetcher(tmp_path / "r1", pins, part_getter=getter, log=lambda m: None).fetch_archive_members(
            [_mrow("pdb/a.png", b"aaa"), _mrow("pdb/zzz.png", b"zzz")])
    assert not list((tmp_path / "r1").rglob("*.png"))                     # the found member is deleted again
    bad = json.loads(json.dumps(pins))
    bad["sources"]["puredocbench"]["archive"]["parts"][1]["sha256"] = "0" * 64
    with pytest.raises(F.FetchError):                                       # a part with the wrong hash
        F.Fetcher(tmp_path / "r2", bad, part_getter=getter, log=lambda m: None).fetch_archive_members(
            [_mrow("pdb/a.png", b"aaa")])
    whole = json.loads(json.dumps(pins))
    whole["sources"]["puredocbench"]["archive"]["sha256"] = "1" * 64
    with pytest.raises(F.FetchError):                                       # the reassembled archive differs
        F.Fetcher(tmp_path / "r3", whole, part_getter=getter, log=lambda m: None).fetch_archive_members(
            [_mrow("pdb/a.png", b"aaa")])
    assert not [p for p in (tmp_path / "r3").rglob("*.png")]               # extracted members deleted
    with pytest.raises(F.FetchError):
        F.Fetcher(tmp_path / "r4", pins, part_getter=getter).fetch_archive_members([_mrow("../a.png", b"aaa")])


def _mini_track(root: Path) -> Path:
    """A minimal valid data folder: one page per component, no captures, no queries."""
    from docrobust.realcapture.artifacts import compute_data_version

    d = root / "realcapture"
    for comp, src in (("c1", "omnidocbench"), ("c2", "puredocbench")):
        (d / comp).mkdir(parents=True)
        files = [_row(b"img-" + comp.encode(), path="images/p.png", source=src),
                 _row(b"ann-" + comp.encode(), path="ann.json", source=src, role="annotations")]
        (d / comp / "files.jsonl").write_text("".join(json.dumps(r) + "\n" for r in files), encoding="utf-8")
        page = {"page_id": "p.png", "file": files[0]["key"], "eligible": False, "excluded_reason": None, "width": None,
                "height": None, "clean_pixel_checksum": "0" * 64}
        (d / comp / "pages.jsonl").write_text(json.dumps(page) + "\n", encoding="utf-8")
        for name in ("captures", "queries", "qrels", "scores"):
            (d / comp / f"{name}.jsonl").write_text("", encoding="utf-8")
    (d / "pins.json").write_text(json.dumps({**PINS, "protocol": "degradis-realcapture-1"}), encoding="utf-8")
    dv = compute_data_version(d)
    files = {}
    for p in sorted(d.rglob("*.json*")):
        rel = p.relative_to(d).as_posix()
        files[rel] = {"sha256": _sha(p.read_bytes()), "bytes": p.stat().st_size, "license": "test"}
    man = {"protocol": "degradis-realcapture-1", "data_version": dv, "files": files, "accepted_data_versions": [dv],
           "accepted_runner_hashes": []}
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return d


def test_fetch_requires_accept_terms_and_writes_nothing(tmp_path, capsys):
    d = _mini_track(tmp_path)
    root = tmp_path / "upstream"
    rc = cli.main(["fetch", "--data-dir", str(d), "--data-root", str(root), "--components", "C1"])
    out = capsys.readouterr().out
    assert rc == cli.REFUSED and "--accept-terms" in out and "research purposes only" in out
    assert not root.exists()


def test_writes_inside_the_repository_are_limited_to_data_cache(tmp_path):
    from docrobust.realcapture import repo_root

    with pytest.raises(cli.Usage):
        cli._writable(repo_root() / "src" / "x", "--work")
    assert cli._writable(repo_root() / "data_cache" / "x", "--work") == (repo_root() / "data_cache" / "x").absolute()
    assert cli._writable(tmp_path / "x", "--work") == (tmp_path / "x").absolute()
