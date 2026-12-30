"""The tool call of Study 2 with one crash removed.

`WRITE tests` (a folder, not a file) raised IsADirectoryError in `coding._tool` and killed a whole cell of the first launch,
before any cell had finished. It is now an error reply the agent can read, like a path outside the repo. Nothing else changes.
`mirror.py` is hash-locked with the plan, so the runner swaps this in: `mirror._tool = tool`.
"""
from __future__ import annotations

from pathlib import Path

from .coding import _tool, parse_tool


def tool(root: Path, reply: str) -> tuple[str, bool, dict]:
    try:
        return _tool(root, reply)
    except (OSError, ValueError):  # a folder, a file used as a folder, a name the file system refuses
        op, args, _ = parse_tool(reply)
        path = args[0] if args else ""
        return f"Error: not a file path {path}", False, {"op": op, "path": path, "error": True}
