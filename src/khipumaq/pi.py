"""Pi coding agent (`@earendil-works/pi-coding-agent`) sessions (`~/.pi/agent/sessions/`).

Each session is an append-only tree stored in a JSONL file under
`${PI_CODING_AGENT_DIR:-~/.pi/agent}/sessions/<encoded-cwd>/<ts>_<id>.jsonl`:
line 1 is a `{"type": "session", "version": 3, "id": ..., "cwd": ...}` header,
and subsequent entries form a tree via `id` and `parentId`. Tree traversal
pairs each assistant prose turn with the nearest user message on its own
ancestor chain, so `/tree` and `/fork` branches never cross-contaminate.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat

from khipumaq.index import EPISODES
from khipumaq.ingest import ingest_raw, label_from_path, label_from_project_dir, trim_raw


def pi_agent_dir():
    return Path(os.environ.get("PI_CODING_AGENT_DIR") or Path.home() / ".pi" / "agent").expanduser()


def allowed_pi_session_roots(root=None):
    """Return resolved session directories trusted for Pi hook ingestion."""
    roots = [
        (Path(root).expanduser().resolve() if root else (pi_agent_dir() / "sessions").resolve())
    ]
    settings_path = pi_agent_dir() / "settings.json"
    if not settings_path.is_symlink() and settings_path.is_file():
        try:
            cfg = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = None
        if isinstance(cfg, dict) and isinstance(cfg.get("sessionDir"), str) and cfg["sessionDir"].strip():
            roots.append(Path(cfg["sessionDir"]).expanduser().resolve())
    return roots


def is_pi_session_file(path):
    """True iff `path` is a non-symlink regular `.jsonl` file whose first non-empty
    JSON record is a Pi session header (`{"type": "session", "id": ...}`)."""
    path = Path(path)
    if path.is_symlink() or path.suffix != ".jsonl":
        return False
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    fd = -1
    try:
        fd = os.open(str(path), os.O_RDONLY | o_nofollow | o_nonblock)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as handle:
            fd = -1
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                return (
                    isinstance(row, dict)
                    and row.get("type") == "session"
                    and isinstance(row.get("id"), str)
                    and bool(row["id"])
                )
        return False
    except (OSError, ValueError):
        return False
    finally:
        if fd >= 0:
            os.close(fd)


@contextmanager
def _session_lock(path):
    """Serialize concurrent hook ingests (`agent_settled` + `session_shutdown`) for
    the same session file so an older read's `trim_raw` cannot truncate a newer write."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    lock_dir = state / "khipumaq" / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(lock_dir.parent, 0o700)
            os.chmod(lock_dir, 0o700)
        except OSError:
            pass
    digest = hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:24]
    lock_path = lock_dir / f"pi-{digest}.lock"
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | o_nofollow, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _records(path):
    """Yield (lineno, dict) pairs from a Pi session JSONL, skipping malformed lines
    (which are still stored verbatim in `raw`)."""
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            yield lineno, row


def _extract_text(content):
    """Extract only visible prose text blocks; thinking and tool calls stay in `raw`."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _entry_ts(entry, message=None):
    ts = entry.get("timestamp")
    if isinstance(ts, str) and ts:
        return ts
    raw_ts = (message or {}).get("timestamp")
    if isinstance(raw_ts, str) and raw_ts:
        return raw_ts
    if isinstance(raw_ts, (int, float)):
        secs = raw_ts / 1000.0 if raw_ts >= 1e12 else float(raw_ts)
        return datetime.fromtimestamp(secs, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    return None


def _decode_session_dir_label(dir_name):
    """Pi encodes a session's cwd as `--<path-with-slashes-replaced-by-dashes>--`."""
    stripped = dir_name.strip("-")
    if not stripped:
        return "pi"
    return label_from_project_dir(f"-{stripped}")


def pi_label(path, header_cwd=None, cwd_hint=None):
    """Return (label, source): 'header', 'hook', 'dir', or 'none'."""
    if header_cwd:
        return label_from_path(header_cwd), "header"
    if cwd_hint:
        return label_from_path(cwd_hint), "hook"
    parent_name = Path(path).parent.name
    if parent_name.startswith("--") and parent_name.endswith("--") and parent_name.strip("-"):
        return _decode_session_dir_label(parent_name), "dir"
    return "pi", "none"


def _nearest_user_ancestor(entry, by_id):
    cur_id = entry.get("parentId")
    visited = set()
    while cur_id and cur_id not in visited:
        visited.add(cur_id)
        parent = by_id.get(cur_id)
        if parent is None:
            break
        if parent.get("type") == "message":
            msg = parent.get("message")
            if isinstance(msg, dict) and msg.get("role") == "user":
                return _extract_text(msg.get("content")), _entry_ts(parent, msg)
        cur_id = parent.get("parentId")
    return None


def _nearest_model_ancestor(entry, by_id):
    cur_id = entry.get("parentId")
    visited = set()
    while cur_id and cur_id not in visited:
        visited.add(cur_id)
        parent = by_id.get(cur_id)
        if parent is None:
            break
        if parent.get("type") == "model_change":
            return parent.get("provider"), parent.get("modelId")
        cur_id = parent.get("parentId")
    return (None, None)


def pi_session_to_episodes(
    path,
    experiment_label=None,
    host=None,
    machine_id=None,
    canonical=str,
    cwd_hint=None,
):
    """Yield one episode per assistant message with prose, paired with the nearest
    preceding user message on its tree branch."""
    path = Path(path)
    rows = list(_records(path))
    header = next((r for _, r in rows if r.get("type") == "session"), {})
    session_id = header.get("id") or path.stem
    header_cwd = header.get("cwd") or None

    if experiment_label is not None:
        resolved_label, label_source = experiment_label, "cli"
    else:
        resolved_label, label_source = pi_label(path, header_cwd=header_cwd, cwd_hint=cwd_hint)

    effective_cwd = header_cwd or cwd_hint
    by_id = {}
    last_user, last_user_ts = "", None
    last_provider, last_model_id = None, None

    for lineno, entry in rows:
        entry_id = entry.get("id")
        if entry_id:
            by_id[entry_id] = entry
        etype = entry.get("type")
        if etype == "model_change":
            last_provider = entry.get("provider") or last_provider
            last_model_id = entry.get("modelId") or last_model_id
            continue
        if etype != "message":
            continue
        msg = entry.get("message")
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            last_user = _extract_text(msg.get("content"))
            last_user_ts = _entry_ts(entry, msg)
            continue
        if role != "assistant":
            continue
        text = _extract_text(msg.get("content"))
        if not text.strip():
            continue

        ancestor_user = _nearest_user_ancestor(entry, by_id)
        if ancestor_user is not None:
            prompt, prompt_ts = ancestor_user
        elif "parentId" not in entry:
            prompt, prompt_ts = last_user, last_user_ts
        else:
            prompt, prompt_ts = "", None

        anc_provider, anc_model = _nearest_model_ancestor(entry, by_id)
        provider = msg.get("provider") or anc_provider or last_provider
        model = msg.get("responseModel") or msg.get("model") or anc_model or last_model_id

        key_suffix = entry_id if entry_id else str(lineno)
        pi_meta = {
            "label_source": label_source,
            "cwd": effective_cwd,
            "entry_id": entry_id,
            "parent_id": entry.get("parentId"),
            "provider": provider,
            "stop_reason": msg.get("stopReason"),
            "usage": msg.get("usage"),
        }
        pi_meta = {k: v for k, v in pi_meta.items() if v is not None}

        yield {
            "_key": f"pi-{session_id}-{key_suffix}",
            "session_id": session_id,
            "ts": _entry_ts(entry, msg),
            "model": model,
            "experiment_label": resolved_label,
            "source_file": canonical(path),
            "user_message": prompt,
            "user_ts": prompt_ts,
            "response": text,
            "state": {},
            "state_text": "",
            "activity_log": [],
            "host": host,
            "machine_id": machine_id,
            "pi": pi_meta,
        }


def pi_session_files(root):
    """Return every non-symlink Pi session JSONL under `root` (`~/.pi/agent` or `~/.pi/agent/sessions`)."""
    root = Path(root) if root else None
    if not root or root.is_symlink() or not root.is_dir():
        return []
    sessions_sub = root / "sessions"
    if sessions_sub.is_symlink():
        return []
    base = sessions_sub if sessions_sub.is_dir() else root
    return sorted(p for p in base.rglob("*.jsonl") if is_pi_session_file(p))


def ingest_pi_session(
    db,
    path,
    label=None,
    dry_run=False,
    host=None,
    machine_id=None,
    canonical=str,
    cwd_hint=None,
):
    """Ingest one Pi session JSONL into `raw` and `episodes`. Returns episode count."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"refusing symlinked Pi session file: {path}")
    if dry_run:
        return sum(
            1
            for _ in pi_session_to_episodes(
                path,
                experiment_label=label,
                host=host,
                machine_id=machine_id,
                canonical=canonical,
                cwd_hint=cwd_hint,
            )
        )
    with _session_lock(path):
        episodes = list(
            pi_session_to_episodes(
                path,
                experiment_label=label,
                host=host,
                machine_id=machine_id,
                canonical=canonical,
                cwd_hint=cwd_hint,
            )
        )
        length = ingest_raw(db, path, "pi", host=host, machine_id=machine_id, canonical=canonical)
        trim_raw(db, host, canonical(path), length)
        col = db.collection(EPISODES)
        for episode in episodes:
            col.insert(episode, overwrite=True)
        return len(episodes)


def pi_sweep(db, root, since=None, host=None, machine_id=None, canonical=str):
    """Ingest every Pi session JSONL modified at or after `since` (epoch seconds;
    None for all). Returns (files, episodes)."""
    files = [
        p
        for p in pi_session_files(root)
        if since is None or p.stat().st_mtime >= since
    ]
    count = sum(
        ingest_pi_session(db, f, host=host, machine_id=machine_id, canonical=canonical)
        for f in files
    )
    return (len(files), count)
