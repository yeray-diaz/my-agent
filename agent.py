#!/usr/bin/env python3
"""
Qwen4 coding agent on Ollama, built on LangGraph — with checkpointer + interrupt.

- Checkpointer (MongoDB): the graph's full state is saved after every step, so
  conversations persist and can be resumed by thread id (--session).
- interrupt(): shell commands pause the graph for approval instead of doing
  stdin prompts inside the tool. The caller resumes with Command(resume=...).
- Configuration: typed Pydantic settings (see settings.py), overridable via
  .env, AGENT_* environment variables, or CLI flags.

Usage (from the directory the agent should work in):
  uv run --project my-agent my-agent/agent.py "your task here"
  uv run --project my-agent my-agent/agent.py --session work
  ...add --yes / --think off as needed
"""
from __future__ import annotations

import argparse
import sys
import uuid

import structlog
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.types import Command, interrupt
from pymongo import MongoClient

import tools
from logging_config import setup_logging
from settings import AgentSettings
from tools import (
    tool_list_dir,
    tool_read_file,
    tool_run_command,
    tool_search_files,
    tool_write_file,
)

def system_prompt() -> str:
    """Build the system prompt. Reads tools.WORKSPACE lazily so a repointed
    workspace (e.g. monkeypatched in tests) is reflected rather than frozen
    at import time."""
    return f"""You are a coding agent working autonomously in the directory {tools.WORKSPACE}.
You complete tasks by planning your steps and calling tools to read files,
write code, search, and run commands.

Guidelines:
- Read a file before you edit it.
- After making changes, verify them when possible (run tests, run the code).
- Keep your final answer concise.
- If a task is ambiguous, make a reasonable assumption and state it.
"""

# Set by main(); when True, run_command executes without asking.
AUTO_YES = False


# ---------------------------------------------------------------- tools

@tool
def read_file(path: str, offset: int = 1, limit: int = 2000) -> str:
    """Read a text file. Returns its contents with line numbers."""
    return tool_read_file({"path": path, "offset": offset, "limit": limit})


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file, creating it (and parent dirs) if needed. Overwrites existing files."""
    return tool_write_file({"path": path, "content": content})


@tool
def list_dir(path: str = ".") -> str:
    """List the entries of a directory."""
    return tool_list_dir({"path": path})


@tool
def search_files(pattern: str, path: str = ".") -> str:
    """Search file contents for a regex pattern. Returns matching lines as path:line: text."""
    return tool_search_files({"pattern": pattern, "path": path})


@tool
def run_command(command: str) -> str:
    """Run a shell command in the workspace directory and return its output."""
    if not AUTO_YES:
        # Pause the graph right here. The state (including this message) is
        # checkpointed; the caller resumes us with Command(resume=True/False).
        approved = interrupt({"command": command})
        if not approved:
            return ("Error: the user did not approve this command. "
                    "Do not retry the same command; find another approach.")
    return tool_run_command({"command": command})


TOOLS = [read_file, write_file, list_dir, search_files, run_command]


# ---------------------------------------------------------------- driver

def stream_updates(graph, config, graph_input) -> None:
    """Stream one leg of the turn, logging thinking / tool calls / answers."""
    log = structlog.get_logger()
    for step in graph.stream(graph_input, stream_mode="updates", config=config):
        for node, update in step.items():
            if node == "__interrupt__":
                continue  # handled by run_turn() via get_state()
            for msg in update.get("messages", []):
                if msg.type == "ai":
                    reasoning = msg.additional_kwargs.get("reasoning_content")
                    if reasoning:
                        text = reasoning if isinstance(reasoning, str) else str(reasoning)
                        log.debug("thinking", content=text[:500])
                    for tc in msg.tool_calls or []:
                        log.info("tool_call", tool=tc["name"], args=tc["args"])
                    if not msg.tool_calls and msg.content:
                        log.info("response", content=msg.content)
                elif msg.type == "tool":
                    log.debug("tool_result", tool=msg.name,
                              result=str(msg.content)[:500])


def ask_approval(command: str) -> bool:
    log = structlog.get_logger()
    if not sys.stdin.isatty():
        log.warning("approval_denied", reason="non_interactive", command=command)
        return False
    log.info("approval_requested", command=command)
    try:
        answer = input(f"  ? run `{command}` ? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    approved = answer in ("y", "yes")
    log.info("approval_resolved", command=command, approved=approved)
    return approved


def run_turn(graph, config, graph_input) -> None:
    """Run one turn to completion, resolving any approval interrupts."""
    while True:
        stream_updates(graph, config, graph_input)
        state = graph.get_state(config)
        if not state.interrupts:
            return
        resumes = {}
        for intr in state.interrupts:
            payload = intr.value if isinstance(intr.value, dict) else {}
            resumes[intr.id] = ask_approval(payload.get("command", "?"))
        graph_input = Command(resume=resumes)


def build_graph(settings: AgentSettings, model=None, checkpointer=None):
    """Build the compiled LangGraph agent (model + tools + checkpointer).

    Shared by the CLI (main) and the FastAPI server (server.py). The optional
    ``model`` and ``checkpointer`` arguments exist for testing; production
    callers omit them and get ChatOllama + a MongoDB checkpointer.
    """
    if model is None:
        model = ChatOllama(
            model=settings.model,
            base_url=settings.ollama_host,
            num_ctx=settings.num_ctx,
            reasoning=settings.think,
        )
    if checkpointer is None:
        client = MongoClient(settings.mongodb_uri)
        checkpointer = MongoDBSaver(client, db_name=settings.mongodb_db)
    return create_agent(model, TOOLS, system_prompt=system_prompt(),
                        checkpointer=checkpointer)


def main() -> None:
    global AUTO_YES
    parser = argparse.ArgumentParser(description="Qwen4 agent on Ollama (LangGraph)")
    parser.add_argument("prompt", nargs="?", help="task to perform (omit for REPL)")
    parser.add_argument("--model", default=None,
                        help="override AGENT_MODEL")
    parser.add_argument("--think", choices=["on", "off"], default=None,
                        help="override AGENT_THINK (reasoning mode)")
    parser.add_argument("--yes", action="store_true", default=None,
                        help="auto-approve shell commands (override AGENT_AUTO_YES)")
    parser.add_argument("--session", default=None,
                        help="thread id; reuse a name to resume a past conversation")
    args = parser.parse_args()

    # Settings come from defaults / .env / AGENT_* env vars; CLI flags win.
    settings = AgentSettings()
    if args.model is not None:
        settings.model = args.model
    if args.think is not None:
        settings.think = args.think == "on"
    if args.yes is not None:
        settings.auto_yes = args.yes

    setup_logging(settings.log_format, settings.log_level)
    AUTO_YES = settings.auto_yes

    thread_id = args.session or uuid.uuid4().hex[:12]
    structlog.contextvars.bind_contextvars(
        session=thread_id,
        model=settings.model,
        workspace=str(tools.WORKSPACE),
    )

    graph = build_graph(settings)

    log = structlog.get_logger()
    log.info("agent_start",
             checkpointer=f"{settings.mongodb_uri}/{settings.mongodb_db}",
             think=settings.think, auto_yes=settings.auto_yes)

    def config():
        return {"configurable": {"thread_id": thread_id},
                "recursion_limit": settings.recursion_limit}

    if args.prompt:
        run_turn(graph, config(), {"messages": [args.prompt]})
        return

    log.info("repl_ready", hint="/reset starts a new session, /quit exits")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/reset":
            thread_id = uuid.uuid4().hex[:12]
            structlog.contextvars.bind_contextvars(session=thread_id)
            log.info("session_reset")
            continue
        try:
            run_turn(graph, config(), {"messages": [line]})
        except Exception:
            log.exception("turn_failed")


if __name__ == "__main__":
    main()