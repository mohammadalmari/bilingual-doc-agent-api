"""
The eval command: score the answering function on the eval dataset.

    uv run python -m app.evals run

asks every item of `evals/dataset.toml` of the corpus in the database,
with the models the settings name, prints the scores and writes them, item
by item, to a file under `data/evals/runs/`. The embedding model, the chat
model, the agent mode and the full-text configurations can be chosen for one
run:

    uv run python -m app.evals run --chat-model claude-sonnet-5-5 --item ar-wdr-2026-1
    uv run python -m app.evals run --agent-mode router
    uv run python -m app.evals run --answer-only

The chunks must have been indexed and embedded under the models and
configurations chosen. A dataset that does not check out, a chat model with
no price, an embedding model nothing was embedded with, or full-text
configurations Postgres does not have or the chunks were not indexed under,
end the command with status 1 before anything is asked. So does a
run in which an item ended in an error, after its file is written.
"""

import argparse
import asyncio
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from sqlalchemy import select, text
from sqlmodel import col

from app.answering.chat_model import build_chat_model
from app.core.database import create_engine, create_session_factory
from app.core.settings import Settings, get_settings
from app.core.settings.environment import ROOT_DIR
from app.evals.dataset import DATASET, DatasetError, dataset_checksum, load_dataset
from app.evals.harness import Run, run_items
from app.evals.judge import JUDGE_MODEL, JUDGEMENT_CACHE, Judge, JudgementCache, build_judge_model
from app.evals.prices import PRICES, PriceError, load_price
from app.evals.report import RunParameters, RunReport, describe, summarise
from app.ingestion.chunk import search_vector
from app.ingestion.embedder import Embedder, SentenceTransformerEmbedder
from app.ingestion.manifest import MANIFEST, ManifestError, load_manifest
from app.ingestion.models import Chunk
from app.ingestion.text import FullTextConfigurations
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.service import PASSAGE_LIMIT

RUNS = ROOT_DIR / "data" / "evals" / "runs"


# A few chunks of each language are parsed again under the run's full-text
# configurations, to check that the chunk stage used the same ones.
_SAMPLE_PER_LANGUAGE = 5
_INDEX_SAMPLE = text(
    """
    SELECT id, text FROM (
        SELECT id, text, row_number() OVER (PARTITION BY language ORDER BY id) AS position
        FROM chunk
    ) AS numbered
    WHERE position <= :per_language
    """
)


class RunError(Exception):
    """The run cannot start: something it needs is not there."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.evals", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="score the answering function on the eval items")
    run.add_argument(
        "--item", action="append", default=[], help="only this item id (may be repeated)"
    )
    run.add_argument("--embedding-model", help="instead of FASTAPI_EMBEDDING_MODEL")
    run.add_argument("--chat-model", help="instead of FASTAPI_CHAT_MODEL")
    how = run.add_mutually_exclusive_group()
    how.add_argument(
        "--agent-mode", choices=["tools", "router"], help="instead of FASTAPI_AGENT_MODE"
    )
    how.add_argument(
        "--answer-only",
        action="store_true",
        help="no agent: answer from retrieval's passages, with no tool or route asked for",
    )
    run.add_argument("--full-text-arabic", help="instead of FASTAPI_FULL_TEXT_CONFIGURATION_ARABIC")
    run.add_argument(
        "--full-text-english", help="instead of FASTAPI_FULL_TEXT_CONFIGURATION_ENGLISH"
    )
    run.add_argument(
        "--k",
        type=int,
        default=PASSAGE_LIMIT,
        help=f"passages counted for retrieval recall (default {PASSAGE_LIMIT}, as answering)",
    )
    run.add_argument(
        "--output", type=Path, help="the results file (default: under data/evals/runs/)"
    )
    # For the tests: their own dataset, manifest, prices and cache.
    run.add_argument("--dataset", type=Path, default=DATASET, help=argparse.SUPPRESS)
    run.add_argument("--manifest", type=Path, default=MANIFEST, help=argparse.SUPPRESS)
    run.add_argument("--prices", type=Path, default=PRICES, help=argparse.SUPPRESS)
    run.add_argument("--judgements", type=Path, default=JUDGEMENT_CACHE, help=argparse.SUPPRESS)
    return parser


def _run_settings(arguments: argparse.Namespace, settings: Settings) -> Settings:
    """The settings with this run's choices in place of the configured ones."""
    chosen = {
        "embedding_model": arguments.embedding_model,
        "chat_model": arguments.chat_model,
        "agent_mode": arguments.agent_mode,
        "full_text_configuration_arabic": arguments.full_text_arabic,
        "full_text_configuration_english": arguments.full_text_english,
    }
    return settings.model_copy(
        update={name: value for name, value in chosen.items() if value is not None}
    )


async def _check_database(run: Run, embedding_model: str) -> None:
    """What the run needs from the database, checked before anything is asked."""
    async with run.sessions() as session:
        connection = await session.connection()
        embedded = await connection.scalar(
            text("SELECT EXISTS (SELECT 1 FROM embedding WHERE model = :model)"),
            {"model": embedding_model},
        )
        if not embedded:
            raise RunError(
                f"Nothing is embedded with {embedding_model}: run the embed stage with "
                f"FASTAPI_EMBEDDING_MODEL={embedding_model} first"
            )
        names = {run.configurations.arabic, run.configurations.english}
        found = set(
            await connection.scalars(
                text("SELECT cfgname FROM pg_ts_config WHERE cfgname = ANY(:names)"),
                {"names": sorted(names)},
            )
        )
        if missing := sorted(names - found):
            raise RunError(f"Postgres has no full-text configuration {', '.join(missing)}")
        # Questions are parsed under the run's configurations; chunks were
        # parsed when the chunk stage ran. Under two different ones, full-
        # text search compares stemmed words with whole ones, and the run
        # would be scored as if it measured the configuration it names.
        sample = await connection.execute(_INDEX_SAMPLE, {"per_language": _SAMPLE_PER_LANGUAGE})
        for chunk_id, chunk_text in sample.all():
            same = await connection.scalar(
                select(
                    col(Chunk.search_vector) == search_vector(chunk_text, run.configurations)
                ).where(col(Chunk.id) == chunk_id)
            )
            if not same:
                raise RunError(
                    "The chunks' full-text index differs from what the full-text "
                    f"configurations {run.configurations.arabic} (Arabic) and "
                    f"{run.configurations.english} (other words) give with the current "
                    "code: the chunks are not indexed under them, or the text handling "
                    "changed since. Index them again first, with "
                    f"FASTAPI_FULL_TEXT_CONFIGURATION_ARABIC={run.configurations.arabic} and "
                    f"FASTAPI_FULL_TEXT_CONFIGURATION_ENGLISH={run.configurations.english}: "
                    "uv run python -m app.ingestion index"
                )


async def _run(
    arguments: argparse.Namespace,
    settings: Settings,
    *,
    embedder: Embedder,
    reranker: Reranker,
    chat_model: BaseChatModel,
    judge_model: BaseChatModel,
) -> tuple[RunReport, Judge]:
    manifest = load_manifest(arguments.manifest)
    items = load_dataset(manifest, arguments.dataset).select(arguments.item)
    price = load_price(settings.chat_model, arguments.prices)
    judge = Judge(judge_model, JUDGE_MODEL, JudgementCache(arguments.judgements))
    started_at = datetime.now(UTC)
    engine = create_engine(settings)
    try:
        run = Run(
            sessions=create_session_factory(engine),
            embedder=embedder,
            reranker=reranker,
            chat_model=chat_model,
            threshold=settings.reranker_threshold,
            name_threshold=settings.document_name_threshold,
            configurations=FullTextConfigurations.from_settings(settings),
            mode=settings.agent_mode,
            judge=judge,
            price=price,
            k=arguments.k,
            answer_only=arguments.answer_only,
        )
        await _check_database(run, embedder.model)
        results = await run_items(run, items)
    finally:
        await engine.dispose()
    report = RunReport(
        parameters=RunParameters(
            started_at=started_at,
            dataset_sha256=dataset_checksum(arguments.dataset),
            embedding_model=embedder.model,
            reranker_model=settings.reranker_model,
            reranker_threshold=settings.reranker_threshold,
            chat_model=settings.chat_model,
            agent_mode=None if arguments.answer_only else settings.agent_mode,
            answer_only=arguments.answer_only,
            full_text_configuration_arabic=run.configurations.arabic,
            full_text_configuration_english=run.configurations.english,
            judge_model=JUDGE_MODEL,
            retrieval_k=arguments.k,
        ),
        summary=summarise(results),
        items=results,
    )
    return report, judge


def _local_embedder(model: str) -> Embedder:
    return SentenceTransformerEmbedder(model, download=False)


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    embedder: Callable[[str], Embedder] | None = None,
    reranker: Reranker | None = None,
    chat_model: BaseChatModel | None = None,
    judge_model: BaseChatModel | None = None,
) -> None:
    """
    Run one command. The settings and the models are for the tests to
    replace; by default they are the ones the app would use, with this
    run's choices. `embedder` makes the embedding model from its name, so
    that a replacement still gets the one the run chose.
    """
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments.k < 1:
        parser.error("--k must be at least 1")
    settings = _run_settings(arguments, settings or get_settings())
    try:
        report, judge = asyncio.run(
            _run(
                arguments,
                settings,
                # As the app makes them: nothing is downloaded, and nothing
                # is loaded until the first question.
                embedder=(embedder or _local_embedder)(settings.embedding_model),
                reranker=reranker or CrossEncoderReranker(settings.reranker_model),
                chat_model=chat_model or build_chat_model(settings),
                judge_model=judge_model or build_judge_model(settings),
            )
        )
    except (ManifestError, DatasetError, PriceError, RunError) as error:
        sys.stderr.write(f"{error}\n")
        raise SystemExit(1) from error

    output = arguments.output or RUNS / f"{report.parameters.started_at:%Y%m%dT%H%M%SZ}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"{describe(report)}\n"
        f"judge {judge.model_name}: {judge.asked} judgements made, "
        f"{judge.reused} reused from {arguments.judgements}\n"
        f"wrote {output}\n"
    )
    if report.summary.errors:
        sys.stderr.write(
            f"{report.summary.errors} items ended in an error: see the log above, "
            "and do not compare this run's scores\n"
        )
        raise SystemExit(1)


if __name__ == "__main__":  # pragma: no cover - the tests call main()
    main()
