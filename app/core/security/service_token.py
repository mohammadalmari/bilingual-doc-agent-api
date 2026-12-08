"""
The service credential: how the API knows a request came through the web
app, which checks the demo login. The browser never calls the API itself.
"""

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.settings import SettingsDep

# auto_error off: a missing header and a wrong token get the same answer,
# from below. The scheme still goes into the OpenAPI schema.
_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="ServiceToken",
    description="The service credential the web app sends with every request.",
)

REFUSED = "This API answers the web app only"


def require_service_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    settings: SettingsDep,
) -> None:
    """Refuse, with 401, a request without the service credential or with a wrong one."""
    expected = settings.service_token.get_secret_value().encode()
    # Compared as bytes: compare_digest refuses a str with non-ASCII in it,
    # and a header may carry any bytes.
    sent = credentials.credentials.encode() if credentials is not None else b""
    if not secrets.compare_digest(sent, expected):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            REFUSED,
            headers={"WWW-Authenticate": "Bearer"},
        )
