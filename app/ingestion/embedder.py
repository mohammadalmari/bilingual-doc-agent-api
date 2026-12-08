"""
The embedding model: text in, one vector per text out.

Used twice with the same model, which is what makes the two comparable: by
the embed stage for chunks, and by retrieval for the question. It always runs
in this process, so both work with no internet connection once the weights
are on disk.
"""

import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Protocol, cast

from fastapi import Depends, Request

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


# What a text is to the model: the question searched with, or a chunk
# searched for.
type EmbeddingKind = Literal["query", "passage"]

# The words some models are trained to see before each text, by kind: a
# question and a chunk then land in the parts of the space the model learned
# for each. multilingual-e5 is one; without them its retrieval falls off.
# BGE-M3 takes none. Keyed by the exact name: other sizes of e5 are not
# 1024-dimensional, and its -instruct variant prefixes questions differently.
PREFIXES: dict[str, dict[EmbeddingKind, str]] = {
    "intfloat/multilingual-e5-large": {"query": "query: ", "passage": "passage: "},
}


def with_prefix(model: str, texts: Sequence[str], kind: EmbeddingKind) -> list[str]:
    """The texts as `model` is to be given them, for their kind."""
    prefix = PREFIXES.get(model, {}).get(kind, "")
    return [prefix + text for text in texts]


class Embedder(Protocol):
    """What ingestion and retrieval need from an embedding model."""

    @property
    def model(self) -> str:
        """The name embeddings are stored under."""
        ...

    @property
    def device(self) -> str | None:
        """What the model runs on (`mps`, `cuda`, `cpu`), once it has run; else None."""
        ...

    def embed(self, texts: Sequence[str], *, kind: EmbeddingKind) -> list[list[float]]:
        """
        One unit-length vector per text, in order. `kind` says whether the
        texts are questions or chunks, for a model that treats them apart.
        Blocking, and slow: call it from async code through a worker thread.
        """
        ...


class SentenceTransformerEmbedder:
    """A model from Hugging Face, run locally by sentence-transformers."""

    def __init__(self, model: str, *, download: bool) -> None:
        self.model = model
        # Whether weights that are not on disk may be fetched. The ingestion
        # command says yes. The app says no: a question must not start a
        # download of gigabytes, nor depend on the network at all.
        self._download = download
        self._loaded: SentenceTransformer | None = None
        self._lock = threading.Lock()

    def _load(self) -> SentenceTransformer:
        # On first use, not when the app starts: loading takes seconds and
        # gigabytes, which a process that only serves /health should not pay.
        # The lock stops two first requests from loading it twice.
        with self._lock:
            if self._loaded is None:
                # Imported here because importing torch is slow too.
                from huggingface_hub import try_to_load_from_cache
                from sentence_transformers import SentenceTransformer

                if self._download:
                    # Weights that come as a .bin make transformers fetch a
                    # converted copy as well, in a thread: a second download
                    # of the same size, which nothing here uses.
                    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")
                    self._loaded = SentenceTransformer(self.model)
                else:
                    # By the folder the weights are in, not by name. Given a
                    # name, transformers calls the Hub from that same thread
                    # even with `local_files_only`. A folder it only reads.
                    # The folder is found through one file of it, not
                    # with `snapshot_download`: that refuses a folder
                    # missing any file of the repository, and the embed
                    # stage fetches only what the model loads, not the
                    # ONNX and OpenVINO copies some repositories carry.
                    # Looked up in the cache, not with `hf_hub_download`:
                    # even with `local_files_only` that builds a request's
                    # headers, and building them fetches a list from the Hub.
                    modules = try_to_load_from_cache(self.model, "modules.json")
                    if not isinstance(modules, str):
                        raise FileNotFoundError(
                            f"The embedding model {self.model} is not on disk. Run "
                            "`python -m app.ingestion embed` once to download it."
                        )
                    folder = str(Path(modules).parent)
                    self._loaded = SentenceTransformer(folder, local_files_only=True)
            return self._loaded

    @property
    def device(self) -> str | None:
        # sentence-transformers picks the GPU when there is one: CUDA, or
        # Metal (`mps`) on a Mac when the process runs natively, not in a
        # container. Reported so that a run on the CPU is noticed.
        return None if self._loaded is None else str(self._loaded.device)

    def embed(self, texts: Sequence[str], *, kind: EmbeddingKind) -> list[list[float]]:
        vectors = self._load().encode(
            with_prefix(self.model, texts, kind), normalize_embeddings=True, show_progress_bar=False
        )
        return cast("list[list[float]]", vectors.tolist())


def get_embedder(request: Request) -> Embedder:
    """The app's one embedder, made by the lifespan in ``app.main``."""
    # `app.state` is untyped; the lifespan is the only thing that sets this.
    return cast(Embedder, request.app.state.embedder)


EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
