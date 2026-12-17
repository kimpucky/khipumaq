import io
import json
import os
from pathlib import Path
import time

import pytest

from khipumaq import ingest, pi, setup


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


def _write_pi_session(path: Path, entries: list[dict], extra_raw_lines: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(e) for e in entries]
    if extra_raw_lines:
        lines.extend(extra_raw_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_pi_tree_branching_pairs_each_assistant_with_its_own_branch_prompt(tmp_path):
    session_file = _write_pi_session(
        tmp_path / "sessions" / "--home-kim-projects-demo--" / "2026-12-15_abc.jsonl",
        [
            {"type": "session", "version": 3, "id": "sess-1", "timestamp": "2026-12-15T10:00:00Z", "cwd": "/home/kim/projects/demo"},
            {"type": "model_change", "id": "m1", "parentId": None, "timestamp": "2026-12-15T10:00:01Z", "provider": "anthropic", "modelId": "claude-sonnet-4"},
            {"type": "message", "id": "u1", "parentId": "m1", "timestamp": "2026-12-15T10:00:02Z", "message": {"role": "user", "content": [{"type": "text", "text": "prompt A"}]}},
            # Tool-call-only turn (should be skipped as an episode; thinking must never leak)
            {"type": "message", "id": "a1-tool", "parentId": "u1", "timestamp": "2026-12-15T10:00:03Z", "message": {"role": "assistant", "provider": "anthropic", "model": "claude-sonnet-4", "content": [{"type": "thinking", "thinking": "secret chain"}, {"type": "toolCall", "id": "tc1", "name": "read", "arguments": {"path": "x"}}]}},
            {"type": "message", "id": "tr1", "parentId": "a1-tool", "timestamp": "2026-12-15T10:00:04Z", "message": {"role": "toolResult", "content": [{"type": "text", "text": "file body"}]}},
            {"type": "message", "id": "a1", "parentId": "tr1", "timestamp": "2026-12-15T10:00:05Z", "message": {"role": "assistant", "provider": "anthropic", "model": "claude-sonnet-4", "stopReason": "stop", "usage": {"input": 100, "output": 20}, "content": [{"type": "thinking", "thinking": "hidden thought"}, {"type": "text", "text": "answer A"}]}},
            # Branch B forks back from m1 with prompt B
            {"type": "message", "id": "u2", "parentId": "m1", "timestamp": "2026-12-15T10:01:00Z", "message": {"role": "user", "content": "prompt B"}},
            {"type": "message", "id": "a2", "parentId": "u2", "timestamp": "2026-12-15T10:01:05Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "answer B"}]}},
            # Follow-up on branch A (parent is a1, NOT u2!) -> must still pair with prompt A, not prompt B
            {"type": "message", "id": "u1b", "parentId": "a1", "timestamp": "2026-12-15T10:02:00Z", "message": {"role": "user", "content": "follow-up A"}},
            {"type": "message", "id": "a1b", "parentId": "u1b", "timestamp": "2026-12-15T10:02:05Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "follow-up answer A"}]}},
        ],
        extra_raw_lines=["{broken json line"],
    )

    episodes = list(pi.pi_session_to_episodes(session_file, host="mbp-m5", machine_id="mid-1"))
    assert [(e["user_message"], e["response"]) for e in episodes] == [
        ("prompt A", "answer A"),
        ("prompt B", "answer B"),
        ("follow-up A", "follow-up answer A"),
    ]
    assert episodes[0]["_key"] == "pi-sess-1-a1"
    assert episodes[0]["experiment_label"] == "demo"
    assert episodes[0]["model"] == "claude-sonnet-4"
    assert episodes[0]["pi"]["provider"] == "anthropic"
    assert episodes[0]["pi"]["label_source"] == "header"
    assert episodes[0]["pi"]["usage"] == {"input": 100, "output": 20}
    assert episodes[1]["model"] == "claude-sonnet-4"  # inherited from ancestor model_change
    assert "hidden thought" not in json.dumps(episodes)
    assert "secret chain" not in json.dumps(episodes)


def test_pi_label_precedence(tmp_path):
    p = tmp_path / "sessions" / "--Users-kimnguyen-lima-agent-env--" / "s1.jsonl"
    assert pi.pi_label(p, header_cwd="/Users/kim/other", cwd_hint="/Users/kim/hook") == ("users-kim-other", "header")
    assert pi.pi_label(p, header_cwd=None, cwd_hint="/Users/kim/hook") == ("users-kim-hook", "hook")
    assert pi.pi_label(p, header_cwd=None, cwd_hint=None) == ("users-kimnguyen-lima-agent-env", "dir")
    assert pi.pi_label(tmp_path / "plain.jsonl") == ("pi", "none")


def test_ingest_pi_session_and_sweep(tmp_path):
    fresh = _write_pi_session(
        tmp_path / "sessions" / "--Users-kim-proj--" / "fresh.jsonl",
        [
            {"type": "session", "version": 3, "id": "s-fresh", "timestamp": "2026-12-15T10:00:00Z", "cwd": "/Users/kim/proj"},
            {"type": "message", "id": "u1", "parentId": None, "timestamp": "2026-12-15T10:00:01Z", "message": {"role": "user", "content": "hi"}},
            {"type": "message", "id": "a1", "parentId": "u1", "timestamp": "2026-12-15T10:00:02Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}},
        ],
    )
    old = _write_pi_session(
        tmp_path / "sessions" / "--Users-kim-proj--" / "old.jsonl",
        [
            {"type": "session", "version": 3, "id": "s-old", "timestamp": "2026-12-14T10:00:00Z", "cwd": "/Users/kim/proj"},
            {"type": "message", "id": "u1", "parentId": None, "timestamp": "2026-12-14T10:00:01Z", "message": {"role": "user", "content": "old"}},
            {"type": "message", "id": "a1", "parentId": "u1", "timestamp": "2026-12-14T10:00:02Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "stale"}]}},
        ],
    )
    os.utime(old, (1_000_000, 1_000_000))

    db = _FakeDB()
    assert pi.ingest_pi_session(db, fresh, dry_run=True) == 1
    assert db.collections == {}

    assert pi.pi_sweep(db, tmp_path, since=2_000_000, host="h") == (1, 1)
    episodes = [doc for doc, _ in db.collections[pi.EPISODES].docs]
    assert [e["_key"] for e in episodes] == ["pi-s-fresh-a1"]
    assert pi.pi_sweep(db, tmp_path / "missing") == (0, 0)


def test_ingest_main_pi_hook_stdin_and_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    sess = _write_pi_session(
        tmp_path / "sessions" / "--Users-kim-blog--" / "s.jsonl",
        [
            {"type": "session", "version": 3, "id": "s-hook", "timestamp": "2026-12-15T10:00:00Z"},
            {"type": "message", "id": "u1", "parentId": None, "timestamp": "2026-12-15T10:00:01Z", "message": {"role": "user", "content": "ping"}},
            {"type": "message", "id": "a1", "parentId": "u1", "timestamp": "2026-12-15T10:00:02Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "pong"}]}},
        ],
    )
    db = _FakeDB()
    import khipumaq.db as db_mod
    monkeypatch.setattr(db_mod, "get_database", lambda: db)
    monkeypatch.setattr(ingest, "emit_ingest_event", lambda **kwargs: None)

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"sessionFile": str(sess), "cwd": "/Users/kim/blog"})))
    assert ingest.main(["pi"]) == 0
    assert "ingested 1 episodes" in capsys.readouterr().out
    episodes = [doc for doc, _ in db.collections[pi.EPISODES].docs]
    assert episodes[0]["experiment_label"] == "users-kim-blog"
    assert episodes[0]["pi"]["label_source"] == "hook"

    # Missing file in hook mode exits 0 (lazy session persistence)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"sessionFile": str(tmp_path / "absent.jsonl")})))
    assert ingest.main(["pi"]) == 0

    # Missing explicit path exits 2
    assert ingest.main(["pi", str(tmp_path / "absent.jsonl")]) == 2


def test_install_and_uninstall_pi_preserve_other_mcp_and_refuse_unmanaged_extension(tmp_path):
    agent_dir = tmp_path / ".pi" / "agent"
    mcp_path = agent_dir / "mcp.json"
    mcp_path.parent.mkdir(parents=True)
    mcp_path.write_text(json.dumps({
        "$schema": "https://pi.dev/schemas/mcp.schema.json",
        "mcpServers": {"qhaway": {"command": "/usr/local/bin/qhaway", "args": ["serve"]}},
    }), encoding="utf-8")

    setup.install_pi(agent_dir)
    ext_path = agent_dir / "extensions" / "khipumaq.ts"
    assert ext_path.is_file()
    ext_text = ext_path.read_text(encoding="utf-8")
    assert setup.PI_EXTENSION_MARKER in ext_text
    assert "agent_settled" in ext_text and "session_shutdown" in ext_text
    mcp_cfg = json.loads(mcp_path.read_text(encoding="utf-8"))
    assert "qhaway" in mcp_cfg["mcpServers"]
    assert mcp_cfg["mcpServers"]["khipumaq"]["args"][-1] == "serve"

    # Idempotent reinstall
    setup.install_pi(agent_dir)
    assert ext_path.read_text(encoding="utf-8") == ext_text

    # Uninstall removes only khipumaq
    setup.uninstall_pi(agent_dir)
    assert not ext_path.exists()
    mcp_cfg = json.loads(mcp_path.read_text(encoding="utf-8"))
    assert list(mcp_cfg["mcpServers"]) == ["qhaway"]

    # Refuses to overwrite an unmanaged khipumaq.ts
    ext_path.parent.mkdir(parents=True, exist_ok=True)
    ext_path.write_text("// user custom extension\n", encoding="utf-8")
    with pytest.raises(ValueError, match="khipumaq-managed"):
        setup.install_pi(agent_dir)
    setup.uninstall_pi(agent_dir)
    assert ext_path.read_text(encoding="utf-8") == "// user custom extension\n"


def test_command_prefix_uses_uv_tool_binary_outside_checkout(tmp_path, monkeypatch):
    tool_bin_dir = tmp_path / ".local" / "share" / "uv" / "tools" / "khipumaq" / "bin"
    tool_bin_dir.mkdir(parents=True)
    py = tool_bin_dir / "python"
    cli = tool_bin_dir / "khipumaq"
    py.write_text("", encoding="utf-8")
    cli.write_text("", encoding="utf-8")
    monkeypatch.setattr(setup, "_checkout_root", lambda: None)
    monkeypatch.setattr(setup.sys, "executable", str(py))

    assert setup.command_prefix() == [str(cli)]


def test_pi_hook_and_sweep_reject_symlinks_and_non_session_files(tmp_path, monkeypatch):
    agent_dir = tmp_path / "pi-agent"
    sessions_dir = agent_dir / "sessions" / "--proj--"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent_dir))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    secret = tmp_path / "secret.ini"
    secret.write_text("[database]\npassword = supersecret\n", encoding="utf-8")
    outside_jsonl = _write_pi_session(
        tmp_path / "outside.jsonl",
        [{"type": "session", "version": 3, "id": "s-out", "timestamp": "2026-12-15T10:00:00Z"}],
    )
    not_a_session = sessions_dir / "random.jsonl"
    not_a_session.write_text('{"foo": "bar"}\n', encoding="utf-8")
    sym_in_sessions = sessions_dir / "leak.jsonl"
    sym_in_sessions.symlink_to(secret)

    # Sweep skips both symlinked and non-session .jsonl files
    assert pi.pi_session_files(agent_dir) == []

    db = _FakeDB()
    import khipumaq.db as db_mod
    monkeypatch.setattr(db_mod, "get_database", lambda: db)
    monkeypatch.setattr(ingest, "emit_ingest_event", lambda **kwargs: None)

    for bad_path in (secret, outside_jsonl, not_a_session, sym_in_sessions):
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"sessionFile": str(bad_path)})))
        assert ingest.main(["pi"]) == 0
    assert db.collections == {}

    # Explicit symlink CLI path refused with exit code 2
    assert ingest.main(["pi", str(sym_in_sessions)]) == 2


def test_install_pi_refuses_symlinks_sets_mode_and_dedupes_hooks(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()

    # Symlinked agent_dir refused
    sym_agent = tmp_path / "sym-agent"
    sym_agent.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        setup.install_pi(sym_agent)

    # Symlinked extensions dir refused
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "extensions").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        setup.install_pi(agent_dir)
    assert not (outside / "khipumaq.ts").exists()

    # Normal install sets 0600 on mcp.json and embeds statSync deduplication
    (agent_dir / "extensions").unlink()
    setup.install_pi(agent_dir)
    if os.name != "nt":
        assert (agent_dir / "mcp.json").stat().st_mode & 0o777 == 0o600
    ext_text = (agent_dir / "extensions" / "khipumaq.ts").read_text(encoding="utf-8")
    assert "statSync" in ext_text
    assert "lastIngestedFingerprint" in ext_text

