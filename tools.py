"""Tool implementations for the coding agent.

Pure functions with no LangChain dependency, so they can be unit-tested and
reused anywhere. Paths are sandboxed to the workspace (``WORKSPACE``): anything
that resolves outside it is rejected by ``resolve_path``.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

# ---------------------------------------------------------------- constants

WORKSPACE = Path.cwd().resolve()  # the directory the agent operates in
MAX_TOOL_OUTPUT = 20_000          # chars of tool output kept in context
CMD_TIMEOUT = 300                 # seconds a shell command may run
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv",
             "dist", "build", ".next", "target"}


# ---------------------------------------------------------------- helpers

def resolve_path(p: str) -> Path:
    """Resolve a path inside the workspace; reject anything outside it."""
    path = Path(p)
    path = (WORKSPACE / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(WORKSPACE):
        raise ValueError(f"path escapes the workspace: {p!r}")
    return path


def truncate(text: str) -> str:
    if len(text) > MAX_TOOL_OUTPUT:
        return text[:MAX_TOOL_OUTPUT] + f"\n... [truncated, {len(text)} chars total]"
    return text


# ---------------------------------------------------------------- tools

def tool_read_file(args: dict) -> str:
    path = resolve_path(args["path"])
    if path.is_dir():
        return "Error: that is a directory — use list_dir instead."
    offset = int(args.get("offset", 1))
    limit = int(args.get("limit", 2000))
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    selected = lines[offset - 1: offset - 1 + limit]
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(selected, offset))
    if len(lines) > offset - 1 + len(selected):
        numbered += f"\n[{len(lines)} lines total — use offset/limit to see more]"
    return truncate(numbered)


def tool_write_file(args: dict) -> str:
    path = resolve_path(args["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    path.write_text(args["content"], encoding="utf-8")
    rel = path.relative_to(WORKSPACE)
    return f"{'Overwrote' if existed else 'Created'} {rel} ({len(args['content'])} chars)"


def tool_list_dir(args: dict) -> str:
    path = resolve_path(args.get("path", "."))
    entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    lines = []
    for entry in entries[:200]:
        kind = "dir " if entry.is_dir() else "file"
        lines.append(f"{kind}  {entry.relative_to(WORKSPACE)}")
    if len(entries) > 200:
        lines.append(f"... [{len(entries)} entries total]")
    return truncate("\n".join(lines)) if lines else "(empty directory)"


def tool_search_files(args: dict) -> str:
    root = resolve_path(args.get("path", "."))
    regex = re.compile(args["pattern"])
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            fpath = Path(dirpath) / name
            try:
                if fpath.stat().st_size > 1_000_000:
                    continue
                text = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{fpath.relative_to(WORKSPACE)}:{i}: {line.strip()}")
                    if len(hits) >= 100:
                        return truncate("\n".join(hits) + "\n[match limit reached]")
    if not hits:
        return "No matches."
    return truncate("\n".join(hits))


def tool_run_command(args: dict, confirm) -> str:
    cmd = args["command"]
    if not confirm(cmd):
        return ("Error: the user did not approve this command. "
                "Do not retry the same command; find another approach.")
    try:
        proc = subprocess.run(cmd, shell=True, cwd=WORKSPACE,
                              capture_output=True, text=True, timeout=CMD_TIMEOUT)
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {CMD_TIMEOUT}s."
    out = proc.stdout or ""
    if proc.stderr:
        out += ("\n--- stderr ---\n" + proc.stderr)
    if not out.strip():
        out = "(no output)"
    return truncate(f"exit code: {proc.returncode}\n{out}")