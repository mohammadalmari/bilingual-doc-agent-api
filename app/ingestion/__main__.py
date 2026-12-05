"""
The ingestion command: one sub-command per stage.

    uv run python -m app.ingestion extract report.pdf --id report-2023 --title-en "..."
    uv run python -m app.ingestion chunk
    uv run python -m app.ingestion embed

Each stage can be run on its own and again. `chunk` and `embed` take
`--document ID` to work on one document instead of all.
"""

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable, Sequence
from datetime import date
from pathlib import Path

from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.database import create_engine, create_session_factory
from app.core.settings import Settings, get_settings
from app.ingestion.chunk import chunk
from app.ingestion.embed import embed
from app.ingestion.embedder import Embedder, SentenceTransformerEmbedder
from app.ingestion.extract import DocumentDetails, extract
from app.ingestion.text import FullTextConfigurations

type Stage = Callable[[AsyncSession], Awaitable[str]]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.ingestion", description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)

    extract_ = stages.add_parser("extract", help="read a PDF into a document and its pages")
    extract_.add_argument("path", type=Path, help="the PDF file")
    extract_.add_argument("--id", required=True, help="the document's stable id")
    extract_.add_argument("--title-en", help="its title in English")
    extract_.add_argument("--title-ar", help="its title in Arabic")
    extract_.add_argument("--publisher")
    extract_.add_argument(
        "--publication-date", type=date.fromisoformat, help="Gregorian, YYYY-MM-DD"
    )
    extract_.add_argument("--origin-url", help="where the file was published")

    for name, help_ in (
        ("chunk", "cut the stored pages into chunks"),
        ("embed", "embed the chunks that have no embedding under the configured model"),
    ):
        stage = stages.add_parser(name, help=help_)
        stage.add_argument("--document", help="only this document id")
    return parser


def _stage(arguments: argparse.Namespace, settings: Settings, embedder: Embedder) -> Stage:
    """The chosen stage as a function of a session that says what it did."""

    async def run_extract(session: AsyncSession) -> str:
        details = DocumentDetails(
            id=arguments.id,
            title_en=arguments.title_en,
            title_ar=arguments.title_ar,
            publisher=arguments.publisher,
            publication_date=arguments.publication_date,
            origin_url=arguments.origin_url,
        )
        return (await extract(session, arguments.path, details)).describe()

    async def run_chunk(session: AsyncSession) -> str:
        report = await chunk(
            session,
            arguments.document,
            configurations=FullTextConfigurations.from_settings(settings),
        )
        return report.describe()

    async def run_embed(session: AsyncSession) -> str:
        return f"{await embed(session, embedder, arguments.document)} embeddings"

    return {"extract": run_extract, "chunk": run_chunk, "embed": run_embed}[arguments.stage]


async def _run(stage: Stage, settings: Settings) -> str:
    engine = create_engine(settings)
    try:
        async with create_session_factory(engine)() as session:
            return await stage(session)
    finally:
        await engine.dispose()


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
) -> None:
    """Run one stage. `settings` and `embedder` are for the tests to replace."""
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments.stage == "extract" and not (arguments.title_en or arguments.title_ar):
        parser.error("extract needs --title-en or --title-ar")
    settings = settings or get_settings()
    # Making this does not load the model; only the embed stage uses it.
    embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model, download=True)

    sys.stdout.write(asyncio.run(_run(_stage(arguments, settings, embedder), settings)) + "\n")


if __name__ == "__main__":  # pragma: no cover - the tests call main()
    main()
