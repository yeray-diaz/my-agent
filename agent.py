#!/usr/bin/env python3
"""
mini-agent — a Claude-Code-style coding agent running on Qwen4 via Ollama.

Stdlib only, Python 3.9+. The agent runs in the directory you launch it from
(its workspace) and can read/write files, search code, and run shell commands.

Usage:
  python3 agent.py "your task here"        # single-shot task
  python3 agent.py                         # interactive REPL
  python3 agent.py --yes "task"            # skip shell-command confirmation
  python3 agent.py --think low "task"      # thinking: off|low|high|xhigh
  python3 agent.py --model qwen4:35b-a3b-dflash2-nvfp4 "task"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------- config

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = "http://" + OLLAMA_HOST

MODEL_DEFAULT = "qwen4:35b-a3b-dflash2-nvfp4"
WORKSPACE = Path.cwd().resolve()
MAX_TURNS = 40            # max tool-call rounds per task
MAX_TOOL_OUTPUT = 20_000  # chars of tool output kept in context
CMD_TIMEOUT = 300         # seconds a shell command may run
NUM_CTX = 32_768          # context window requested from Ollama
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv",
             "dist", "build", ".next", "target"}

SYSTEM_PROMPT = f"""You are a coding agent working autonomously in the directory {WORKSPACE}.
You complete tasks by planning your steps and calling tools to read files,
write code, search, and run commands.

Guidelines:
- Read a file before you edit it.
- After making changes, verify them when possible (run tests, run the code).
- Keep your final answer concise.
- If a task is ambiguous, make a reasonable assumption and state it.
"""

# ---------------------------------------------------------------- tools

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


TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file. Returns its contents with line numbers.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the workspace"},
            "offset": {"type": "integer", "description": "First line to show (1-based)"},
            "limit": {"type": "integer", "description": "Max lines to show"},
        }, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write content to a file, creating it (and parent dirs) if needed. Overwrites existing files.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        }, "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "list_dir",
        "description": "List the entries of a directory.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Directory relative to the workspace (default: '.')"},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "search_files",
        "description": "Search file contents for a regex pattern. Returns matching lines as path:line: text.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "Python regular expression"},
            "path": {"type": "string", "description": "Directory to search (default: '.')"},
        }, "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "run_command",
        "description": "Run a shell command in the workspace directory and return its output. The user may be asked to approve it.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
        }, "required": ["command"]}}},
]


def dispatch(name: str, args: dict, confirm) -> str:
    handlers = {
        "read_file": lambda a: tool_read_file(a),
        "write_file": lambda a: tool_write_file(a),
        "list_dir": lambda a: tool_list_dir(a),
        "search_files": lambda a: tool_search_files(a),
        "run_command": lambda a: tool_run_command(a, confirm),
    }
    handler = handlers.get(name)
    if handler is None:
        return f"Error: unknown tool {name!r}."
    try:
        return handler(args)
    except Exception as exc:  # tool errors go back to the model, not the crash
        return f"Error: {exc}"


# ---------------------------------------------------------------- ollama

def ollama_chat(messages: list, model: str, think: str):
    """Stream /api/chat. Yields each partial assistant message."""
    body = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "stream": True,
        "think": think,
        "options": {"num_ctx": NUM_CTX},
    }
    req = urllib.request.Request(
        OLLAMA_HOST + "/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            chunk = json.loads(line)
            yield chunk.get("message", {})
            if chunk.get("done"):
                break


def make_confirm(auto_yes: bool):
    def confirm(cmd: str) -> bool:
        if auto_yes:
            return True
        if not sys.stdin.isatty():
            print(style("  x run_command needs --yes when not interactive", "2"), flush=True)
            return False
        answer = input(f"  ? run `{cmd}` ? [y/N] ").strip().lower()
        return answer in ("y", "yes")
    return confirm


def style(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() else text


# ---------------------------------------------------------------- agent loop

def run_task(user_input: str, model: str, think: str, auto_yes: bool,
             messages: list) -> None:
    messages.append({"role": "user", "content": user_input})
    confirm = make_confirm(auto_yes)

    for _turn in range(MAX_TURNS):
        content_parts, tool_calls = [], []
        saw_thinking = False
        try:
            for msg in ollama_chat(messages, model, think):
                if msg.get("thinking"):
                    if not saw_thinking:
                        print(style("  thinking...", "2"), flush=True)
                        saw_thinking = True
                    sys.stdout.write(style(msg["thinking"], "2"))
                    sys.stdout.flush()
                if msg.get("content"):
                    if saw_thinking:
                        print("\n", flush=True)
                        saw_thinking = False
                    sys.stdout.write(msg["content"])
                    sys.stdout.flush()
                    content_parts.append(msg["content"])
                if msg.get("tool_calls"):
                    tool_calls = msg["tool_calls"]
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            print(f"\nOllama error {exc.code}: {detail}", file=sys.stderr)
            return
        except urllib.error.URLError:
            print(f"\nCannot reach Ollama at {OLLAMA_HOST} — is it running? "
                  f"(ollama serve)", file=sys.stderr)
            return
        if saw_thinking:
            print()
        elif content_parts:
            print()

        assistant_msg = {"role": "assistant", "content": "".join(content_parts)}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)

        if not tool_calls:
            return  # model produced a final answer — task complete

        for call in tool_calls:
            fn = call.get("function", {})
            name = fn.get("name", "?")
            args = fn.get("arguments", {})
            if isinstance(args, str):  # some responses hand back raw JSON
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            brief = json.dumps(args, ensure_ascii=False)
            print(style(f"  > {name} {brief[:120]}", "36"), flush=True)
            result = dispatch(name, args, confirm)
            messages.append({"role": "tool", "content": result, "name": name})

    print(style(f"\n[stopped: hit the {MAX_TURNS}-turn limit]", "33"))


# ---------------------------------------------------------------- cli

def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4 agent on Ollama")
    parser.add_argument("prompt", nargs="?", help="task to perform (omit for interactive mode)")
    parser.add_argument("--model", default=MODEL_DEFAULT)
    parser.add_argument("--think", default="high",
                        choices=["off", "low", "high", "xhigh"],
                        help="thinking level (default: high)")
    parser.add_argument("--yes", action="store_true",
                        help="auto-approve shell commands (no confirmation)")
    args = parser.parse_args()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if args.prompt:
        run_task(args.prompt, args.model, args.think, args.yes, messages)
        return

    print(f"mini-agent on {args.model} — workspace: {WORKSPACE}")
    print("type a task, /reset to clear history, /quit to exit\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/reset":
            messages.clear()
            messages.append({"role": "system", "content": SYSTEM_PROMPT})
            print("(history cleared)")
            continue
        run_task(line, args.model, args.think, args.yes, messages)


if __name__ == "__main__":
    main()