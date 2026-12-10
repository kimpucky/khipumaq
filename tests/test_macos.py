import plistlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from khipumaq import ingest, setup


def test_darwin_identity_is_stable_and_normalized(monkeypatch):
    monkeypatch.setattr(ingest.sys, "platform", "darwin")
    result = SimpleNamespace(stdout=plistlib.dumps([{"IOPlatformUUID": "12345678-ABCD-EF12-3456-123456789ABC"}]))
    monkeypatch.setattr(ingest.subprocess, "run", lambda *args, **kwargs: result)
    assert ingest.read_machine_id() == "12345678abcdef123456123456789abc"
    assert ingest.read_machine_id() == "12345678abcdef123456123456789abc"


def test_explicit_identity_file_wins_on_darwin(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest.sys, "platform", "darwin")
    path = tmp_path / "machine-id"
    path.write_text(" explicit-id \n")
    assert ingest.read_machine_id(path) == "explicit-id"


def test_darwin_identity_errors_are_visible(monkeypatch):
    monkeypatch.setattr(ingest.sys, "platform", "darwin")
    result = SimpleNamespace(stdout=plistlib.dumps([{}]))
    monkeypatch.setattr(ingest.subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(KeyError):
        ingest.read_machine_id()


def test_launchd_schedule_is_idempotent_and_removable(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(setup, "command_prefix", lambda: ["/local/khipumaq"])
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda args, **kwargs: calls.append(args))
    setup.install_launchd()
    path = tmp_path / "Library/LaunchAgents/com.fsgeek.khipumaq.sweep.plist"
    document = plistlib.loads(path.read_bytes())
    assert document["ProgramArguments"] == ["/local/khipumaq", "sweep"]
    assert document["StartCalendarInterval"] == {"Hour": 3, "Minute": 15}
    assert path.stat().st_mode & 0o777 == 0o600
    assert Path(document["StandardErrorPath"]).stat().st_mode & 0o777 == 0o600
    setup.install_launchd()
    assert plistlib.loads(path.read_bytes()) == document
    setup.uninstall_launchd()
    assert not path.exists()
    assert sum("bootstrap" in call for call in calls) == 2
    assert sum("bootout" in call for call in calls) == 2


def test_launchd_preserves_unmanaged_job(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    path = tmp_path / "Library/LaunchAgents/com.fsgeek.khipumaq.sweep.plist"
    path.parent.mkdir(parents=True)
    original = plistlib.dumps({"Label": "other-job"})
    path.write_bytes(original)
    with pytest.raises(ValueError):
        setup.install_launchd()
    assert path.read_bytes() == original
    with pytest.raises(ValueError):
        setup.uninstall_launchd()
    assert path.read_bytes() == original


def test_hook_runner_keeps_ingest_result_and_payload(monkeypatch):
    import io
    from khipumaq import hook_runner
    monkeypatch.setattr(hook_runner.sys, "stdin", io.StringIO("hook-payload"))
    def run(args, **kwargs):
        assert args[-2:] == ["khipumaq.ingest", "codex"]
        assert kwargs == {"input": "hook-payload", "text": True, "timeout": 300}
        return SimpleNamespace(returncode=2)
    monkeypatch.setattr(hook_runner.subprocess, "run", run)
    assert hook_runner.main(["codex"]) == 2


def test_hook_runner_reports_timeout(monkeypatch):
    import io
    from khipumaq import hook_runner
    monkeypatch.setattr(hook_runner.sys, "stdin", io.StringIO("hook-payload"))
    def run(args, **kwargs):
        raise hook_runner.subprocess.TimeoutExpired(args, 300)
    monkeypatch.setattr(hook_runner.subprocess, "run", run)
    assert hook_runner.main(["claude-session"]) == 124


def test_codex_discovery_includes_flat_archives_and_dated_rollouts(tmp_path):
    archive = tmp_path / "rollout-2026-02-21T00-00-00-archived.jsonl"
    current = tmp_path / "2026/10/01/rollout-2026-10-01T00-00-00-current.jsonl"
    current.parent.mkdir(parents=True)
    archive.write_text("")
    current.write_text("")
    (tmp_path / "other.jsonl").write_text("")
    assert ingest.codex_rollout_files(tmp_path) == [archive, current]
