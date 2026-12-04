"""
Readiness check for load balancers and uptime monitors: can this instance
serve a request right now?

Not a liveness probe. It fails while the database is away, and restarting
the app then does not help: it would refuse to start.
"""

import logging

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.core.database import SessionDep

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(session: SessionDep) -> dict[str, str]:
    """Report 200 only if the app can also reach the database."""
    try:
        await (await session.connection()).execute(text("SELECT 1"))
    except SQLAlchemyError as error:
        # The response says only that it failed; the reason belongs in the log.
        logger.error("Health check could not query the database", exc_info=error)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Database unavailable") from error
    return {"status": "ok"}
