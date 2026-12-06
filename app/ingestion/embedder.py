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
from typing import TYPE_CHECKING, Annotated, Protocol, cast

from fastapi import Depends, Request

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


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

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """
        One unit-length vector per text, in order. Blocking, and slow: call
        it from async code through a worker thread.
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
                from huggingface_hub import snapshot_download
                from huggingface_hub.errors import LocalEntryNotFoundError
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
                    try:
                        folder = snapshot_download(self.model, local_files_only=True)
                    except LocalEntryNotFoundError as error:
                        raise FileNotFoundError(
                            f"The embedding model {self.model} is not on disk. Run "
                            "`python -m app.ingestion embed` once to download it."
                        ) from error
                    self._loaded = SentenceTransformer(folder, local_files_only=True)
            return self._loaded

    @property
    def device(self) -> str | None:
        # sentence-transformers picks the GPU when there is one: CUDA, or
        # Metal (`mps`) on a Mac when the process runs natively, not in a
        # container. Reported so that a run on the CPU is noticed.
        return None if self._loaded is None else str(self._loaded.device)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._load().encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return cast("list[list[float]]", vectors.tolist())


def get_embedder(request: Request) -> Embedder:
    """The app's one embedder, made by the lifespan in ``app.main``."""
    # `app.state` is untyped; the lifespan is the only thing that sets this.
    return cast(Embedder, request.app.state.embedder)


EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
