"""Small helpers and constants shared by the test modules."""

# Written out rather than imported from the app: if a path changed by
# accident, the tests should notice.
HEALTH = "/health"

# Nothing listens on port 1, so connecting is refused at once.
UNREACHABLE_DATABASE_URL = "postgresql+psycopg://nobody@127.0.0.1:1/nowhere"
