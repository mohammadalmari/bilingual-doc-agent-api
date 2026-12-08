"""
Unit tests for the embedding model's input: the prefixes a model is trained
to see before a question and before a chunk. No database; the
sentence-transformers model is replaced by one that records its input.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from app.ingestion.embedder import EmbeddingKind, SentenceTransformerEmbedder, with_prefix

E5 = "intfloat/multilingual-e5-large"
BGE_M3 = "BAAI/bge-m3"


@pytest.mark.parametrize(
    ("model", "kind", "text", "given"),
    [
        (E5, "query", "How much pipeline was replaced?", "query: How much pipeline was replaced?"),
        (E5, "passage", "42 kilometres of pipeline", "passage: 42 kilometres of pipeline"),
        # Arabic is prefixed the same way: the prefix is the model's, not the text's.
        (E5, "query", "كم بلغت الإيرادات؟", "query: كم بلغت الإيرادات؟"),
        (
            E5,
            "passage",
            "بلغت الإيرادات ٥٨ مليون دينار",
            "passage: بلغت الإيرادات ٥٨ مليون دينار",
        ),
        # BGE-M3 is trained without prefixes.
        (BGE_M3, "query", "How much pipeline was replaced?", "How much pipeline was replaced?"),
        (BGE_M3, "passage", "بلغت الإيرادات", "بلغت الإيرادات"),
        # e5's -instruct variant takes a different query form: not guessed.
        (f"{E5}-instruct", "query", "revenue", "revenue"),
    ],
)
def test_a_text_is_given_the_prefix_its_model_and_kind_call_for(
    model: str, kind: EmbeddingKind, text: str, given: str
) -> None:
    assert with_prefix(model, [text], kind) == [given]


def test_the_sentence_transformers_embedder_gives_the_model_the_prefixed_texts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded: list[list[str]] = []

    class Vectors:
        def __init__(self, count: int) -> None:
            self.count = count

        def tolist(self) -> list[list[float]]:
            return [[1.0, 0.0]] * self.count

    class RecordingModel:
        device = "cpu"

        def __init__(self, name: str, **_: Any) -> None:
            self.name = name

        def encode(self, texts: Sequence[str], **_: Any) -> Vectors:
            encoded.append(list(texts))
            return Vectors(len(texts))

    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "true")
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", RecordingModel)
    embedder = SentenceTransformerEmbedder(E5, download=True)

    embedder.embed(["revenue in 2023"], kind="query")
    embedder.embed(["Revenue was 58.3 million dinars."], kind="passage")

    assert encoded == [["query: revenue in 2023"], ["passage: Revenue was 58.3 million dinars."]]


def test_the_app_loads_a_model_from_disk_whose_folder_lacks_files_it_does_not_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    The embed stage fetches what the model loads; a repository can carry
    more (ONNX and OpenVINO copies). The app must not ask for those.
    """
    # A Hugging Face cache as the embed stage leaves it: the commit's file
    # listing, as the Hub gave it, and only the files the model loads.
    repository = tmp_path / "models--test--partial"
    folder = repository / "snapshots" / "abc123"
    folder.mkdir(parents=True)
    (folder / "modules.json").write_text("[]", encoding="utf-8")
    (repository / "refs").mkdir()
    (repository / "refs" / "main").write_text("abc123", encoding="utf-8")
    (repository / "trees").mkdir()
    listing = {
        "format_version": 1,
        "files": {
            "modules.json": {"size": 2, "blob_id": "a"},
            "onnx/model.onnx_data": {"size": 2_235_363_328, "blob_id": "b"},
        },
    }
    (repository / "trees" / "abc123.json").write_text(json.dumps(listing), encoding="utf-8")
    loaded: list[str] = []

    class RecordingModel:
        device = "cpu"

        def __init__(self, path: str, **_: Any) -> None:
            loaded.append(path)

        def encode(self, texts: Sequence[str], **_: Any) -> Any:
            class Vectors:
                def tolist(self) -> list[list[float]]:
                    return [[1.0]] * len(texts)

            return Vectors()

    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", RecordingModel)
    embedder = SentenceTransformerEmbedder("test/partial", download=False)

    embedder.embed(["a question"], kind="query")

    assert loaded == [str(folder)]


def test_the_app_says_how_to_fetch_a_model_that_is_not_on_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    embedder = SentenceTransformerEmbedder("test/not-downloaded", download=False)

    with pytest.raises(FileNotFoundError, match="test/not-downloaded is not on disk"):
        embedder.embed(["a question"], kind="query")
