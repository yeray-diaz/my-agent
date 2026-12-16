#!/usr/bin/env python3
"""
FastAPI server exposing the LangGraph Qwen4 agent as an HTTP API.

Sessions are identified by a ``thread_id``. Agent state — including pending
command approvals — is persisted by the MongoDB checkpointer, so a single turn
can span multiple requests:

  POST /sessions/{thread_id}/messages    send a task; runs until the agent
                                         finishes or needs an approval
  POST /sessions/{thread_id}/approvals   approve/deny pending commands, then
                                         continue (same response shape)

Request/response shapes are defined as Pydantic models in ``schemas.py``.

Run with:
  uv run --project my-agent uvicorn server:app --app-dir my-agent --port 8000
"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import NamedTuple

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import ResponseValidationError
from fastapi.responses import JSONResponse
from langgraph.types import Command

import agent
from agent import build_graph
from logging_config import setup_logging
from schemas import (
    ApprovalIn,
    AwaitingApprovalOut,
    CompleteOut,
    Event,
    HealthOut,
    MessageIn,
    PendingApproval,
    SessionOut,
    ToolCallEvent,
    ToolResultEvent,
    TurnOut,
)
from settings import AgentSettings

log = structlog.get_logger()


# ---------------------------------------------------------------- app setup

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = AgentSettings()
    setup_logging(settings.log_format, settings.log_level)
    agent.AUTO_YES = settings.auto_yes
    app.state.settings = settings
    app.state.graph = build_graph(settings)
    log.info("server_start", model=settings.model,
             checkpointer=f"{settings.mongodb_uri}/{settings.mongodb_db}",
             auto_yes=settings.auto_yes)
    yield


app = FastAPI(title="Qwen4 Agent", version="0.1.0", lifespan=lifespan)


@app.exception_handler(ResponseValidationError)
async def response_validation_error(_: Request,
                                    exc: ResponseValidationError) -> JSONResponse:
    # response_model=TurnOut rejected the response at serialization time: a
    # bug in this file, not an agent failure — log it distinctly. (Endpoint-
    # level ValidationError catches cover the construction path instead.)
    # NB: don't log exc.errors() itself — ctx/input values may not be
    # JSON-renderable and could raise from inside the handler.
    log.exception("schema_violation", n_errors=len(exc.errors()))
    return JSONResponse(status_code=500,
                        content={"detail": "response schema violation"})


# ---------------------------------------------------------------- core

class TurnResult(NamedTuple):
    """What a settled turn produced. A NamedTuple so the fields are
    self-describing — reordering can't silently swap two values at call
    sites the way a plain tuple could."""

    response_text: str | None
    events: list[Event]
    approvals: list[PendingApproval]


def run_until_settled(graph, thread_id: str, graph_input) -> TurnResult:
    """Run the graph until it completes or pauses on an interrupt.

    Returns a ``TurnResult`` with the final response text, the stream events
    as typed schema models, and any pending approvals as ``PendingApproval``
    objects.
    """
    settings = app.state.settings
    config = {"configurable": {"thread_id": thread_id},
              "recursion_limit": settings.recursion_limit}
    events: list[Event] = []
    response_text = None

    for step in graph.stream(graph_input, stream_mode="updates", config=config):
        for node, update in step.items():
            if node == "__interrupt__":
                continue
            for msg in update.get("messages", []):
                if msg.type == "ai":
                    for tc in msg.tool_calls or []:
                        log.info("tool_call", tool=tc["name"], args=tc["args"])
                        # Normalize malformed args instead of 500ing the turn.
                        args = tc["args"] if isinstance(tc["args"], dict) \
                            else {"raw": str(tc["args"])}
                        events.append(ToolCallEvent(tool=tc["name"], args=args))
                    if not msg.tool_calls and msg.content:
                        log.info("response", content=msg.content)
                        # Flatten multimodal content blocks to their text
                        # parts, so the wire stays a clean string.
                        content = msg.content
                        if isinstance(content, list):
                            text = "\n".join(
                                b.get("text", "") for b in content
                                if isinstance(b, dict)
                                and b.get("type") == "text")
                            # No text blocks (e.g. image-only message): keep
                            # the raw form rather than silently dropping it.
                            content = text if text else content
                        response_text = str(content)
                elif msg.type == "tool":
                    log.debug("tool_result", tool=msg.name,
                              result=str(msg.content)[:500])
                    events.append(ToolResultEvent(tool=msg.name,
                                                  result=str(msg.content)[:500]))

    approvals: list[PendingApproval] = []
    for intr in graph.get_state(config).interrupts:
        payload = intr.value if isinstance(intr.value, dict) else {}
        cmd = payload.get("command")
        # Coerce rather than 500: keeps the wire a superset of the pre-model
        # pass-through behavior if a future interrupt carries non-str data.
        approvals.append(PendingApproval(
            id=intr.id, command=str(cmd) if cmd is not None else None))
    return TurnResult(response_text=response_text, events=events,
                      approvals=approvals)


def build_result(result: TurnResult) -> TurnOut:
    """Build the turn response model: awaiting_approval or complete."""
    if result.approvals:
        return AwaitingApprovalOut(approvals=result.approvals,
                                   events=result.events)
    return CompleteOut(response=result.response_text, events=result.events)


def _bind(session_id: str) -> None:
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(session=session_id,
                                           model=app.state.settings.model)


# ---------------------------------------------------------------- endpoints

@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut()


@app.post("/sessions", response_model=SessionOut)
def create_session() -> SessionOut:
    """Generate a fresh thread_id. Sessions are created lazily: the id is just
    a key, and the checkpoint is written on the first message that uses it."""
    thread_id = uuid.uuid4().hex
    log.info("session_created", thread_id=thread_id)
    return SessionOut(thread_id=thread_id)


@app.post("/sessions/{thread_id}/messages", response_model=TurnOut)
def send_message(thread_id: str, body: MessageIn) -> TurnOut:
    _bind(thread_id)
    try:
        result = run_until_settled(
            app.state.graph, thread_id, {"messages": [body.message]})
    except Exception:
        # Deliberately broad: a pydantic ValidationError raised deep inside
        # the graph (e.g. malformed tool-call args from a small model) is an
        # agent failure, not a schema bug — don't mislabel it as one.
        # Serialization failures of response_model are caught by the
        # ResponseValidationError handler above.
        log.exception("turn_failed")
        raise HTTPException(status_code=500, detail="agent turn failed")
    log.info("turn_awaiting_approval" if result.approvals else "turn_complete",
             events=len(result.events), approvals=len(result.approvals))
    return build_result(result)


@app.post("/sessions/{thread_id}/approvals", response_model=TurnOut)
def resolve_approvals(thread_id: str, body: ApprovalIn) -> TurnOut:
    _bind(thread_id)
    try:
        result = run_until_settled(
            app.state.graph, thread_id, Command(resume=body.decisions))
    except Exception:
        # See send_message: graph-internal ValidationErrors are agent
        # failures, not schema bugs.
        log.exception("resume_failed")
        raise HTTPException(status_code=500, detail="resume failed")
    log.info("turn_awaiting_approval" if result.approvals else "turn_complete",
             events=len(result.events), approvals=len(result.approvals))
    return build_result(result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
