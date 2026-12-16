"""Command-line interface: run the agent from a terminal.

Streams the graph's updates, prompts for shell-command approvals on stdin, and
offers a single-shot or interactive REPL mode.

Usage (from the directory the agent should work in):
  uv run --project my-agent my-agent/cli.py "your task here"
  uv run --project my-agent my-agent/cli.py --session work
  ...add --yes / --think off as needed
"""
from __future__ import annotations

import argparse
import sys
import uuid

import structlog
from langgraph.types import Command

import agent
from agent import build_graph
from logging_config import setup_logging
from settings import AgentSettings
from tools import WORKSPACE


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


# ---------------------------------------------------------------- entry point

def main() -> None:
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
    agent.AUTO_YES = settings.auto_yes

    thread_id = args.session or uuid.uuid4().hex[:12]
    structlog.contextvars.bind_contextvars(
        session=thread_id,
        model=settings.model,
        workspace=str(WORKSPACE),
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