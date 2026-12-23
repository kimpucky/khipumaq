"""Regression tests confirming ArangoDB `queries` telemetry is disabled."""

from khipumaq import mcp_server
from khipumaq.history import QueryHistory


def test_query_history_never_touches_database():
    called = []

    def fail_db():
        called.append(True)
        raise AssertionError("QueryHistory must not touch the database")

    history = QueryHistory(fail_db, project="test-project")
    history.search(
        query="needle",
        scope="all",
        since=None,
        until=None,
        limit=10,
        result={"total": 1, "hits": [{"key": "ep-1", "score": 1.0}]},
        elapsed=0.01,
    )
    history.recall(key="ep-1", found=True)
    history.describe()

    assert called == []


def test_mcp_tools_do_not_write_query_history_or_events(tmp_path, monkeypatch):
    log_path = tmp_path / "events.jsonl"
    monkeypatch.setenv("LLM_MEMORY_EVENT_LOG", str(log_path))

    database = object()
    monkeypatch.setattr(mcp_server, "get_database", lambda: database)
    monkeypatch.setattr(
        mcp_server,
        "_search",
        lambda db, q, **kwargs: {"total": 1, "hits": [{"key": "ep-1"}]},
    )
    monkeypatch.setattr(
        mcp_server,
        "_recall",
        lambda db, key, context=0: {"_key": key},
    )
    monkeypatch.setattr(
        mcp_server,
        "_describe",
        lambda db: {"episodes": 1, "labels": []},
    )

    assert mcp_server.search("needle")["total"] == 1
    assert mcp_server.recall("ep-1") == {"_key": "ep-1"}
    assert mcp_server.describe()["episodes"] == 1
    assert not log_path.exists()
    assert not (tmp_path / "event-key").exists()
