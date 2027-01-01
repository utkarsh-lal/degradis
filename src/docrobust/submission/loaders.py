"""Load any retriever: one of ours, the user's own Python file, MTEB's loader, or Sentence Transformers.

Checked with real models on 31 December 2026: the MTEB route gives ColPali v1.3 its known clean score on the earnings slides
(nDCG@5 0.664; MTEB publishes 0.667). The Sentence Transformers route has run with a real model, but its scores have not been
compared with published ones.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import sys
from importlib import metadata
from pathlib import Path

LOADERS = ("auto", "file", "degradis", "mteb", "sentence-transformers")
#: filled by resolve(), so that the real-capture tool can find the model as it finds any wrapper module
MODEL_SPECS: dict[str, dict] = {}


class _Batches:
    """Batches in the form MTEB's loaders read: an iterable of dicts, with `.dataset.features` naming the columns."""

    def __init__(self, columns: dict[str, list], batch_size: int) -> None:
        self.columns, self.batch_size = columns, batch_size
        self.dataset, self.features, self.column_names = self, dict.fromkeys(columns), list(columns)

    def __len__(self) -> int:
        return -(-len(next(iter(self.columns.values()))) // self.batch_size)

    def __iter__(self):
        for i in range(0, len(next(iter(self.columns.values()))), self.batch_size):
            yield {k: v[i:i + self.batch_size] for k, v in self.columns.items()}


def _vectors(out, normalize: bool) -> list:
    """One float16 tensor per item; rows of zeros, which some loaders add to fill a batch, are dropped."""
    import torch

    items = []
    for v in out:
        v = torch.as_tensor(v).detach().cpu().float()
        if v.ndim == 2:
            v = v[v.abs().sum(-1) > 0]
        items.append((torch.nn.functional.normalize(v, dim=-1) if normalize else v).to(torch.float16))
    return items


def _pil(images) -> list:
    from PIL import Image

    return [Image.fromarray(im) for im in images]


def _mteb():
    """MTEB, without its notes about data sets that have nothing to do with this benchmark."""
    import logging
    import warnings

    logging.getLogger("mteb.abstasks").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=".*currently in beta")
    import mteb

    return mteb


class MtebRetriever:
    """A model through MTEB's own loader, with the settings MTEB uses for ViDoRe V3."""

    def __init__(self, model_id, revision=None, device=None):
        mteb = _mteb()
        self.model_id, self.loaded_revision = model_id, revision
        similarity = str(getattr(mteb.get_model_meta(model_id, revision), "similarity_fn_name", "")).lower().split(".")[-1]
        kinds = {"maxsim": ("maxsim", False), "max_sim": ("maxsim", False), "cosine": ("dot", True),
                 "dot": ("dot", False), "dot_product": ("dot", False)}
        if similarity not in kinds:
            raise SystemExit(f"MTEB compares this model's vectors with {similarity!r}, which the benchmark does not support; "
                             "use your own Python file (--file)")
        self.scoring, self.normalize = kinds[similarity]
        try:
            self.model = mteb.get_model(model_id, revision=revision, device=device)
        except ImportError as error:  # MTEB names the missing package and how to install it
            raise SystemExit(f"{error}\nThen run the same command again.") from None
        self.task = mteb.get_task("Vidore3FinanceEnRetrieval").metadata

    def _encode(self, columns, prompt_type, batch_size):
        from mteb.types import PromptType

        with contextlib.redirect_stderr(io.StringIO()):  # one progress bar per batch would fill the screen
            out = self.model.encode(_Batches(columns, batch_size), task_metadata=self.task, hf_split="test",
                                    hf_subset="default", prompt_type=PromptType(prompt_type), batch_size=batch_size)
        return _vectors(out, self.normalize)

    def embed_queries(self, texts, batch_size=16):
        return self._encode({"text": list(texts), "query": list(texts)}, "query", batch_size)

    def embed_pages(self, images, batch_size=4):
        return self._encode({"image": _pil(images)}, "document", batch_size)


class SentenceTransformersRetriever:
    """A single-vector model through Sentence Transformers, with the prompts saved in the model."""

    scoring = "dot"
    trust_remote_code = False  # set by --trust-remote-code: runs code from the model's page

    def __init__(self, model_id, revision=None, device=None):
        from sentence_transformers import SentenceTransformer

        self.model_id, self.loaded_revision = model_id, revision
        self.model = SentenceTransformer(model_id, revision=revision, device=device,
                                         trust_remote_code=self.trust_remote_code)
        self.normalize = self.model.similarity_fn_name == "cosine"

    def embed_queries(self, texts, batch_size=16):
        return _vectors(self.model.encode_query(list(texts), batch_size=batch_size, show_progress_bar=False), self.normalize)

    def embed_pages(self, images, batch_size=4):
        return _vectors(self.model.encode_document(_pil(images), batch_size=batch_size, show_progress_bar=False), self.normalize)


def _from_file(model: str, path: Path) -> dict:
    """The MODEL_SPECS entry of the user's file (the form of examples/quickstart_retriever.py) for this model."""
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    spec = importlib.util.spec_from_file_location("degradis_user_model", path)
    sys.modules["degradis_user_model"] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    specs = getattr(module, "MODEL_SPECS", {})
    found = [s for k, s in specs.items() if model in (k, s.get("model_id"))]
    if len(found) != 1:
        raise SystemExit(f"{path}: MODEL_SPECS must hold one entry for {model!r}; it holds {sorted(specs)}")
    return found[0]


def resolve(model: str, loader: str = "auto", file: Path | None = None, revision: str | None = None,
            trust_remote_code: bool = False) -> tuple[dict, str]:
    """(registry entry of the model, name of the loader used). The entry's revision is always a full commit if the model is
    on Hugging Face, so that a later run cannot silently use another version."""
    import docrobust.corruptions  # noqa: F401  -- must be imported before torch on Windows
    from docrobust.retrieval import models

    if file is not None or loader == "file":
        if file is None:
            raise SystemExit("--loader file needs --file my_model.py")
        spec, used = _from_file(model, Path(file)), "own file"
    else:
        spec, used = None, loader
        if loader in ("auto", "degradis"):
            ours = models.load_specs()
            spec = ours.get(model) or next((s for s in ours.values() if s["model_id"] == model), None)
            used = "degradis"
            if spec is None and loader == "degradis":
                raise SystemExit(f"Degradis has no loader of its own for {model!r}")
        if spec is None and loader in ("auto", "mteb"):
            try:
                mteb = _mteb()
                known = mteb.get_model_meta(model, fetch_from_hf=False).revision
                if revision and known and revision != known:
                    raise SystemExit(f"MTEB loads this model only at commit {known}; leave --revision out, or use another loader")
                spec = {"model_id": model, "wrapper": MtebRetriever, "revision": known}
                used = f"MTEB {metadata.version('mteb')}"
            except ImportError:
                if loader == "mteb":
                    raise SystemExit("MTEB is not installed:  python -m pip install \"mteb[image]\"") from None
            except KeyError:
                if loader == "mteb":
                    raise SystemExit(f"MTEB has no loader for {model!r}") from None
        if spec is None:
            try:
                used = f"Sentence Transformers {metadata.version('sentence-transformers')}"
            except metadata.PackageNotFoundError:
                raise SystemExit("no loader found: install MTEB or Sentence Transformers, or write a short Python file "
                                 "(copy examples/quickstart_retriever.py) and pass it with --file") from None
            SentenceTransformersRetriever.trust_remote_code = trust_remote_code
            spec = {"model_id": model, "wrapper": SentenceTransformersRetriever}
    spec = models._normalize_spec("model", {"embedding_type": "multi", **spec}, __name__)
    spec["revision"] = full_revision(spec["model_id"], revision or spec["revision"])
    MODEL_SPECS.clear()
    MODEL_SPECS[re.sub(r"[^A-Za-z0-9._-]+", "_", spec["model_id"])] = spec
    return spec, used


def full_revision(model_id: str, revision: str | None) -> str | None:
    """The 40-character commit on Hugging Face; the given value if the model is not there."""
    if revision and re.fullmatch("[0-9a-f]{40}", revision):
        return revision
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HFValidationError, HfHubHTTPError

    try:
        return HfApi().model_info(model_id, revision=revision).sha
    except (HFValidationError, HfHubHTTPError, OSError):
        return revision


def build(spec: dict, device: str | None = None, dtype: str | None = None):
    import torch

    from docrobust.retrieval.models import build_retriever

    return build_retriever(spec, device=device, dtype=getattr(torch, dtype) if dtype else None)
