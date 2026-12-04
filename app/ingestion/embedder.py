"""
The embedding model: text in, one vector per text out.

Used twice with the same model, which is what makes the two comparable: by
the embed stage for chunks, and by retrieval for the question. It always runs
in this process, so both work with no internet connection once the weights
are on disk.
"""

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
                from sentence_transformers import SentenceTransformer

                self._loaded = SentenceTransformer(self.model, local_files_only=not self._download)
            return self._loaded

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
