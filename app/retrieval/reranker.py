"""
The re-ranker: a question and some texts in, one relevance score per text out.

A cross-encoder reads the question and a text together, which is more exact
than comparing two embeddings and too slow to do for every chunk. Retrieval
runs it on the few candidates its two searches agree on. It always runs in
this process, from weights already on disk, so retrieval works with no
internet connection.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Protocol, cast

import anyio
import anyio.to_thread
from fastapi import Depends, Request

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

# The most tokens of a question and a text the model reads together; what is
# over is cut from the longer of the two. Without it the limit is the
# model's own, 8,192 for bge-reranker-v2-m3, and the cost of a pair grows
# with the square of its length: a question of the longest size the route
# takes is 1,700 tokens in vocalised Arabic, and 30 pairs of 2,900 tokens in
# one pass need gigabytes. A chunk is 400 tokens or so (513 in unvocalised
# Arabic), so with a question of ordinary length nothing is cut.
MAX_PAIR_TOKENS = 1024


class Reranker(Protocol):
    """What retrieval needs from a re-ranking model."""

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        """
        One score per text, in order: higher means the text says more about
        the question. Slow. Async so that a model can make questions wait
        their turn without each holding a thread while it waits.
        """
        ...


class CrossEncoderReranker:
    """A cross-encoder from Hugging Face, run locally by sentence-transformers."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._loaded: CrossEncoder | None = None
        # One pass at a time. Each may take the memory MAX_PAIR_TOKENS
        # allows, and every question asked at once would otherwise take it
        # again. A limiter and not a lock inside the thread: a question
        # waits its turn in async code, where it holds none of the worker
        # threads the rest of the app shares, and leaves the queue when its
        # caller has gone.
        self._turn = anyio.CapacityLimiter(1)

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        # The model blocks for as long as it computes. Once a pass has
        # started it runs to its end, and its turn is held until then.
        return await anyio.to_thread.run_sync(self._score, question, texts, limiter=self._turn)

    def _score(self, question: str, texts: Sequence[str]) -> list[float]:
        scores = self._load().predict([(question, text) for text in texts], show_progress_bar=False)
        return cast("list[float]", scores.tolist())

    def _load(self) -> CrossEncoder:
        # On first use, not when the app starts, and once: see the embedder,
        # which does the same for the same reasons. No lock: only the pass
        # whose turn it is gets here.
        if self._loaded is None:
            # Imported here because importing torch is slow too.
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError
            from sentence_transformers import CrossEncoder

            # Never downloaded from here: a question must not start a
            # download of gigabytes, nor depend on the network at all.
            # Loaded by the folder the weights are in, not by name, as the
            # embedder is: given a name, transformers calls the Hub even
            # with `local_files_only`.
            try:
                folder = snapshot_download(self.model, local_files_only=True)
            except LocalEntryNotFoundError as error:
                raise FileNotFoundError(
                    f"The re-ranking model {self.model} is not on disk. Run "
                    f"`uv run hf download {self.model}` once to download it."
                ) from error
            self._loaded = CrossEncoder(folder, local_files_only=True, max_length=MAX_PAIR_TOKENS)
        return self._loaded


def get_reranker(request: Request) -> Reranker:
    """The app's one re-ranker, made by the lifespan in ``app.main``."""
    # `app.state` is untyped; the lifespan is the only thing that sets this.
    return cast(Reranker, request.app.state.reranker)


RerankerDep = Annotated[Reranker, Depends(get_reranker)]
