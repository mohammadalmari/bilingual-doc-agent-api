"""
The ingestion command.

The documents of the sources manifest, in the order they are worked on:

    uv run python -m app.ingestion download   # fetch, and check each checksum
    uv run python -m app.ingestion grade      # the grader report; stores nothing
    uv run python -m app.ingestion ingest     # extract, chunk and embed each
    uv run python -m app.ingestion sources    # write the sources list

One stage at a time, for any PDF:

    uv run python -m app.ingestion extract report.pdf --id report-2023 --title-en "..."
    uv run python -m app.ingestion chunk
    uv run python -m app.ingestion embed

Each can be run on its own and again. All but `extract` and `sources` take
`--document ID` to work on one document instead of all.
"""

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable, Sequence
from datetime import date
from pathlib import Path

import httpx
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.database import create_engine, create_session_factory
from app.core.settings import Settings, get_settings
from app.ingestion.chunk import chunk
from app.ingestion.corpus import NotDownloadedError, grade_documents, ingest_documents
from app.ingestion.download import DownloadError, download
from app.ingestion.embed import describe_embedded, embed
from app.ingestion.embedder import Embedder, SentenceTransformerEmbedder
from app.ingestion.extract import DocumentDetails, extract
from app.ingestion.manifest import (
    MANIFEST,
    SOURCES_LIST_NAME,
    ManifestError,
    load_manifest,
    render_sources_list,
)
from app.ingestion.text import FullTextConfigurations

# The sub-commands that work from the manifest without the database.
_OFFLINE = ("download", "grade", "sources")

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

    for name, help_ in (
        ("download", "fetch the manifest's documents and check each one's checksum"),
        ("grade", "grade the downloaded documents page by page; stores nothing"),
        ("ingest", "extract, chunk and embed the manifest's documents"),
    ):
        stage = stages.add_parser(name, help=help_)
        stage.add_argument("--document", help="only this document id")
        stage.add_argument("--manifest", type=Path, default=MANIFEST, help=argparse.SUPPRESS)

    sources = stages.add_parser("sources", help="write the sources list from the manifest")
    sources.add_argument(
        "--check", action="store_true", help="only say whether the sources list is up to date"
    )
    sources.add_argument("--manifest", type=Path, default=MANIFEST, help=argparse.SUPPRESS)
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
        return describe_embedded(await embed(session, embedder, arguments.document), embedder)

    async def run_ingest(session: AsyncSession) -> str:
        documents = load_manifest(arguments.manifest).select(arguments.document)
        lines = await ingest_documents(
            session,
            documents,
            settings.sources_dir,
            embedder=embedder,
            configurations=FullTextConfigurations.from_settings(settings),
        )
        return "\n".join(lines)

    stages = {"extract": run_extract, "chunk": run_chunk, "embed": run_embed, "ingest": run_ingest}
    return stages[arguments.stage]


def _offline(
    arguments: argparse.Namespace, settings: Settings, transport: httpx.BaseTransport | None
) -> str:
    """Run a sub-command that needs no database; what it did, as text."""
    manifest = load_manifest(arguments.manifest)
    if arguments.stage == "sources":
        path = arguments.manifest.parent / SOURCES_LIST_NAME
        rendered = render_sources_list(manifest)
        if arguments.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != rendered:
                raise ManifestError(
                    f"{path} does not match the manifest; run `python -m app.ingestion sources`"
                )
            return f"{path} matches the manifest"
        path.write_text(rendered, encoding="utf-8")
        return f"wrote {path} ({len(manifest.document)} documents)"
    documents = manifest.select(arguments.document)
    if arguments.stage == "download":
        lines = download(
            documents, settings.sources_dir, mirror=settings.sources_mirror, transport=transport
        )
    else:
        lines = grade_documents(documents, settings.sources_dir)
    return "\n".join(lines)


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
    transport: httpx.BaseTransport | None = None,
) -> None:
    """
    Run one sub-command. `settings`, `embedder` and `transport` (what
    `download` fetches through) are for the tests to replace.

    A manifest that is wrong, a download that fails or does not check out,
    or a document `ingest` is given that is not downloaded ends the command
    with status 1 and says why on standard error. `grade` reports a missing
    document on its own line, as failing.
    """
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments.stage == "extract" and not (arguments.title_en or arguments.title_ar):
        parser.error("extract needs --title-en or --title-ar")
    settings = settings or get_settings()
    # Making this does not load the model; only embedding uses it.
    embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model, download=True)

    try:
        if arguments.stage in _OFFLINE:
            output = _offline(arguments, settings, transport)
        else:
            output = asyncio.run(_run(_stage(arguments, settings, embedder), settings))
    except (ManifestError, DownloadError, NotDownloadedError) as error:
        sys.stderr.write(f"{error}\n")
        raise SystemExit(1) from error
    sys.stdout.write(output + "\n")


if __name__ == "__main__":  # pragma: no cover - the tests call main()
    main()
