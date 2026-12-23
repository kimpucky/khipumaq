"""Regression tests confirming operational telemetry logging is disabled."""

from khipumaq.observability import (
    _query_digest,
    emit_ingest_event,
    emit_recall_event,
    emit_search_event,
)


def test_observability_emitters_are_noops_and_write_no_files(tmp_path, monkeypatch):
    log_path = tmp_path / "events.jsonl"
    monkeypatch.setenv("LLM_MEMORY_EVENT_LOG", str(log_path))

    assert _query_digest("private query") is None
    assert (
        emit_search_event(
            query="private query",
            scope="all",
            since=None,
            until=None,
            total=1,
            returned=1,
            keys=["ep-1"],
        )
        is False
    )
    assert emit_recall_event(key="ep-1", found=True) is False
    assert (
        emit_ingest_event(
            kind="pi",
            label="test",
            host="h",
            count=1,
            source_file=tmp_path / "session.jsonl",
        )
        is False
    )

    assert not log_path.exists()
    assert not (tmp_path / "event-key").exists()
