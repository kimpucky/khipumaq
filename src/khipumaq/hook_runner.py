"""Bound detached Codex ingestion without requiring GNU timeout."""

import subprocess
import sys


def main():
    payload = sys.stdin.read()
    try:
        result = subprocess.run(
            [sys.executable, "-m", "khipumaq.ingest", "codex"],
            input=payload, text=True, timeout=300,
        )
    except subprocess.TimeoutExpired:
        print("khipumaq: Codex ingestion exceeded 300 seconds", file=sys.stderr)
        return 124
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
