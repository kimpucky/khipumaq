"""Query-history telemetry is disabled in this fork (never writes `queries`)."""

import time

QUERIES = "queries"
MAX_HITS = 100


class QueryHistory:
    """No-op query recorder: keeps API compatibility without writing telemetry."""

    def __init__(self, get_db, project=None):
        self._get_db = get_db
        self.session = None
        self.project = project
        self.host = None
        self.client: dict | None = None

    def search(self, *, query, scope, since, until, limit, result, elapsed):
        return None

    def recall(self, *, key, found):
        return None

    def describe(self):
        return None


def timed(fn, *args, **kwargs):
    """Call fn and return (result, seconds)."""
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start
