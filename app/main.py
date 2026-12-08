from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from asyncer import asyncify
from fastapi import APIRouter, Depends, FastAPI

from app.answering import router as questions
from app.answering.chat_model import build_chat_model
from app.conversations import router as conversations
from app.core import health
from app.core.database import check_connection, create_engine, create_session_factory
from app.core.logs import configure_logging
from app.core.security import install_security
from app.core.security.middleware import OPENAPI_URL
from app.core.security.service_token import require_service_token
from app.core.settings import Settings, get_settings
from app.core.settings.security import MAX_BODY_SIZE
from app.core.tracing import build_tracer
from app.documents import router as documents
from app.ingestion.embedder import SentenceTransformerEmbedder
from app.retrieval.reranker import CrossEncoderReranker


def create_app(settings: Settings | None = None) -> FastAPI:
    """
    Build the app.

    A factory, because the middleware is fixed when the app is created: tests
    pass their own settings to get, say, a production-mode app.
    """
    settings = settings or get_settings()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        # Opened here, not in create_app: the pool belongs to the event loop
        # that serves the requests, and importing this module must not connect.
        engine = create_engine(settings)
        try:
            # Creating an engine doesn't connect. Without this an unreachable
            # database would only show up on the first request.
            await check_connection(engine)
            app.state.engine = engine
            app.state.sessions = create_session_factory(engine)
            # None of these loads or calls a model yet: the embedder and
            # the re-ranker read their weights on first use, the chat model
            # is a client.
            app.state.embedder = SentenceTransformerEmbedder(
                settings.embedding_model, download=False
            )
            app.state.reranker = CrossEncoderReranker(settings.reranker_model)
            app.state.chat_model = build_chat_model(settings)
            # Does nothing with tracing off; on, it connects to nothing
            # until the first trace is sent.
            tracer = build_tracer(settings)
            app.state.tracer = tracer
            try:
                yield
            finally:
                # What is still to be sent, before the process ends. Off the
                # loop: with Langfuse down, the flush waits out its timeout.
                await asyncify(tracer.shutdown)()
        finally:
            await engine.dispose()

    app = FastAPI(
        title="Bilingual Doc Agent",
        debug=settings.debug,
        # Without the schema there are no interactive docs either, so this one
        # switch turns /openapi.json, /docs and /redoc off outside DEBUG.
        openapi_url=OPENAPI_URL if settings.docs_enabled else None,
        max_body_size=MAX_BODY_SIZE,
        lifespan=lifespan,
    )
    install_security(app, settings)
    # Open to load balancers and the compose health check, which have no
    # token; it says nothing about the documents.
    app.include_router(health.router)
    # Everything else answers the web app only. A new router goes in here.
    web_app_only = APIRouter(dependencies=[Depends(require_service_token)])
    web_app_only.include_router(questions.router)
    web_app_only.include_router(documents.router)
    web_app_only.include_router(conversations.router)
    app.include_router(web_app_only)

    return app


app = create_app()
