# The service credential

## What is this?

A shared secret, `API_SERVICE_TOKEN`, that the web app sends with every
request it forwards, as `Authorization: Bearer <token>`. Every route of the
API but `/health` refuses a request without it, so a question or a source
document can only be had through the web app, behind its demo login. The
API knows that a request came through the web app, not who is signed in.

## Why a token, when the API is not published?

In compose the API has no port on the host and answers only the host name
`api`, so the browser cannot reach it. That is the network's doing, and
another deployment may lay the network out differently. The token makes the
rule the API's own: whatever can reach it, only the web app is answered.
User accounts are out of scope (spec, "Out of Scope"); one token for one
caller is enough for that rule.

## Where the code is

| What | Where |
| ---- | ----- |
| The setting, its development default and the rules for production | `app/core/settings/security.py` |
| The check, a dependency | `app/core/security/service_token.py` |
| Which routers need it | `create_app()` in `app/main.py` |
| The tests | `tests/core/test_service_token.py`; the refusals of a source document in `tests/documents/test_documents.py` |

## How it works

### The setting

Read from `API_SERVICE_TOKEN`, not a `FASTAPI_*` name: the web app reads the
same variable, so one value serves both, and compose passes it to both. It
is a `SecretStr`, kept out of reprs and logs.

- **In debug mode** it defaults to `dev-only-service-token`, the web app's
  development default, so the two run together with no setup.
- **Outside debug mode** the app does not start without it, with the
  development default, or with a blank one.

### The check

`require_service_token` is a dependency on one router that holds the
questions, documents and conversations routers; `/health` is included
beside it, outside. A new router goes inside, so it is covered with no
change to the check.

It reads the header through FastAPI's `HTTPBearer`, so the scheme is in the
OpenAPI schema and the interactive docs (debug mode) have an Authorize
button. A missing header, another scheme and a wrong token all get the
same 401 with `WWW-Authenticate: Bearer`. The comparison is constant-time
(`secrets.compare_digest`), on bytes, so a header with Arabic or other
non-ASCII in it is refused, not an error.

The check runs before the route's own parameters are validated and before
the route runs, so nothing reaches the database or the models. A body that
is not JSON at all may still be answered by FastAPI's decode error first,
which says nothing about the data.

## What a first-time reader should know

- **The middleware is unchanged.** Allowed hosts, HTTPS, CORS and the
  security headers act before the check, as they did before it. CORS
  preflights are answered by the CORS middleware and never reach it.
- **`/health` stays open** for load balancers and the compose health check,
  which have no token. It says only whether the database can be queried.
- **Unknown paths are 404, not 401.** Only the app's own routes are behind
  the check.
- **Calling the API by hand** needs the header:
  `curl -H 'Authorization: Bearer dev-only-service-token' ...` in debug
  mode. The ingestion command and the eval harness call the app's functions
  directly, not over HTTP, and need no token.
- **Changing the token** means changing it for the web app too, then
  restarting both. There is no second token to roll over to.
