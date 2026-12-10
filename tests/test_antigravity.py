import io
import json
from pathlib import Path

from khipumaq import antigravity, ingest


class _FakeCollection:
    def __init__(self):
        self.docs = []

    def insert(self, doc, overwrite=False):
        self.docs.append((doc, overwrite))

    def insert_many(self, docs, overwrite=False):
        for doc in docs:
            self.docs.append((doc, overwrite))

    def import_bulk(self, docs, **kwargs):
        for doc in docs:
            self.docs.append((doc, True))

    def delete_many(self, keys):
        return []


class _FakeDB:
    def __init__(self):
        self.collections = {}

    def has_collection(self, name):
        return name in self.collections

    def create_collection(self, name):
        return self.collections.setdefault(name, _FakeCollection())

    def collection(self, name):
        return self.collections.setdefault(name, _FakeCollection())


def _write_transcript(conv_dir: Path, records: list[dict]):
    logs = conv_dir / ".system_generated" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    transcript = logs / "transcript_full.jsonl"
    transcript.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return transcript


def test_antigravity_label_prefers_history_then_hook_then_paths_then_none(tmp_path):
    conv = tmp_path / "brain" / "conv-1"
    transcript = _write_transcript(
        conv,
        [{"type": "USER_INPUT", "content": "/home/u/projects/proj-a " * 3, "created_at": "2026-01-01T00:00:00Z"}],
    )

    assert antigravity.antigravity_label(conv, transcript, {"conv-1": "/Users/kim/blog"}, workspace_hint="/Users/kim/other") == (
        "users-kim-blog",
        "history",
    )
    assert antigravity.antigravity_label(conv, transcript, {}, workspace_hint="/Users/kim/blog") == (
        "users-kim-blog",
        "hook",
    )
    assert antigravity.antigravity_label(conv, transcript, {}, workspace_hint=None) == (
        "proj-a",
        "paths",
    )

    conv_empty = tmp_path / "brain" / "conv-2"
    transcript_empty = _write_transcript(conv_empty, [{"type": "USER_INPUT", "content": "hi", "created_at": "2026-01-01T00:00:00Z"}])
    assert antigravity.antigravity_label(conv_empty, transcript_empty, {}) == ("antigravity", "none")


def test_ingest_antigravity_session_dry_run_and_write(tmp_path):
    conv = tmp_path / "brain" / "conv-1"
    _write_transcript(
        conv,
        [
            {"type": "USER_INPUT", "content": "hello", "created_at": "2026-01-01T00:00:00Z"},
            {"type": "PLANNER_RESPONSE", "step_index": 1, "content": "world", "created_at": "2026-01-01T00:00:01Z"},
            {"type": "PLANNER_RESPONSE", "step_index": 2, "content": "   ", "created_at": "2026-01-01T00:00:02Z"},
        ],
    )
    db = _FakeDB()
    assert antigravity.ingest_antigravity_session(db, conv, dry_run=True, workspace_hint="/Users/kim/blog") == 1
    assert db.collections == {}

    count = antigravity.ingest_antigravity_session(db, conv, dry_run=False, workspace_hint="/Users/kim/blog")
    assert count == 1
    episodes = [doc for doc, _ in db.collections[antigravity.EPISODES].docs]
    assert len(episodes) == 1
    assert episodes[0]["experiment_label"] == "users-kim-blog"
    assert episodes[0]["antigravity"]["label_source"] == "hook"
    assert episodes[0]["user_message"] == "hello"
    assert episodes[0]["response"] == "world"


def test_ingest_main_antigravity_hook_stdin_and_missing_transcript(tmp_path, monkeypatch, capsys):
    conv = tmp_path / "brain" / "conv-hook"
    transcript_full = _write_transcript(
        conv,
        [
            {"type": "USER_INPUT", "content": "ping", "created_at": "2026-01-01T00:00:00Z"},
            {"type": "PLANNER_RESPONSE", "step_index": 0, "content": "pong", "created_at": "2026-01-01T00:00:01Z"},
        ],
    )
    transcript = transcript_full.with_name("transcript.jsonl")
    transcript.write_text("", encoding="utf-8")

    db = _FakeDB()
    import khipumaq.db as db_mod
    monkeypatch.setattr(db_mod, "get_database", lambda: db)
    monkeypatch.setattr(ingest, "emit_ingest_event", lambda **kwargs: None)

    hook_payload = json.dumps({
        "conversationId": "conv-hook",
        "transcriptPath": str(transcript),
        "workspacePaths": ["/Users/kim/blog"],
    })
    monkeypatch.setattr("sys.stdin", io.StringIO(hook_payload))
    assert ingest.main(["antigravity"]) == 0
    out = capsys.readouterr().out
    assert "ingested 1 episodes" in out
    episodes = [doc for doc, _ in db.collections[antigravity.EPISODES].docs]
    assert episodes[0]["experiment_label"] == "users-kim-blog"

    # Missing transcript in hook mode exits 0 (lazy transcript creation)
    missing_payload = json.dumps({
        "conversationId": "missing",
        "transcriptPath": str(tmp_path / "brain" / "missing" / ".system_generated" / "logs" / "transcript.jsonl"),
    })
    monkeypatch.setattr("sys.stdin", io.StringIO(missing_payload))
    assert ingest.main(["antigravity"]) == 0

    # Missing transcript with explicit PATH exits 2
    assert ingest.main(["antigravity", str(tmp_path / "brain" / "missing")]) == 2
