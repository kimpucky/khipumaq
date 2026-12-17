"""Bound detached hook ingestion without requiring GNU timeout, which macOS
lacks. Takes the `khipumaq.ingest` subcommand (`codex`, `claude-session`,
`antigravity`, or `pi`) as its one argument and passes the hook JSON through
on stdin."""

import subprocess
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    subcommand = argv[0] if argv else "codex"
    payload = sys.stdin.read()
    try:
        result = subprocess.run(
            [sys.executable, "-m", "khipumaq.ingest", subcommand],
            input=payload, text=True, timeout=300,
        )
    except subprocess.TimeoutExpired:
        print(f"khipumaq: {subcommand} ingestion exceeded 300 seconds", file=sys.stderr)
        return 124
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
