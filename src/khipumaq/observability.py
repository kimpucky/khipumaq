"""Operational event logging is disabled in this fork (zero telemetry)."""

from pathlib import Path


def _query_digest(text):
    return None


def emit_search_event(*, query, scope, since, until, total, returned, keys) -> bool:
    return False


def emit_recall_event(*, key, found) -> bool:
    return False


def emit_ingest_event(*, kind, label, host, count, source_file) -> bool:
    return False


def _event_log_path() -> Path:
    return Path.home() / ".local/state/llm-memory/events.jsonl"
