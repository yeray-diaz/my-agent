#!/usr/bin/env python3
"""
FastAPI server exposing the LangGraph Qwen4 agent as an HTTP API.

Sessions are identified by a ``thread_id``. Agent state — including pending
command approvals — is persisted by the MongoDB checkpointer, so a single turn
can span multiple requests:

  POST /token                              mint a JWT (gated by the api key)
  POST /sessions                           generate a fresh thread_id
  POST /sessions/{thread_id}/messages      send a task (JSON result)
  POST /sessions/{thread_id}/messages/stream  send a task (SSE stream)
  POST /sessions/{thread_id}/approvals     approve/deny pending commands (JSON)
  POST /sessions/{thread_id}/approvals/stream approve/deny (SSE stream)

Security
--------
- Session endpoints require ``Authorization: Bearer <jwt>`` (see ``auth.py``).
  With an empty ``AGENT_JWT_SECRET`` auth is disabled and all requests act as a
  single default owner (dev mode).
- Every checkpoint is namespaced by the token's ``sub`` (owner), so one owner
  can never read or resume another owner's session.

Request/response shapes are defined as Pydantic models in ``schemas.py``.

Run with:
  uv run --project my-agent uvicorn server:app --app-dir my-agent --port 8000
"""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.types import Command

import agent
from agent import build_graph
from auth import DEV_OWNER, checkpoint_thread_id, create_token, verify_token
from logging_config import setup_logging
from schemas import (
    ApprovalIn,
    AwaitingApprovalOut,
    CompleteOut,
    HealthOut,
    MessageIn,
    PendingApproval,
    SessionOut,
    TokenIn,
    TokenOut,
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
             auto_yes=settings.auto_yes,
             auth_enabled=bool(settings.jwt_secret))
    yield


app = FastAPI(title="Qwen4 Agent", version="0.1.0", lifespan=lifespan)


# ---------------------------------------------------------------- auth

async def get_owner(authorization: str | None = Header(default=None)) -> str:
    """Dependency: resolve the requesting owner from the bearer token.

    Returns ``DEV_OWNER`` when auth is disabled (empty ``AGENT_JWT_SECRET``).
    """
    settings = app.state.settings
    if not settings.jwt_secret:
        return DEV_OWNER
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    sub = verify_token(authorization[len("Bearer "):], settings)
    if sub is None:
        raise HTTPException(status_code=401, detail="invalid or expired token")
    return sub


# ---------------------------------------------------------------- core

async def _aiter_turn(graph, owner: str, thread_id: str, graph_input):
    """Run one turn, yielding typed events then a terminal status model.

    The checkpoint is addressed under ``owner``'s namespace so sessions cannot
    be crossed. Yields ``ToolCallEvent`` / ``ToolResultEvent`` as the agent
    works, then a final ``CompleteOut`` or ``AwaitingApprovalOut``.
    """
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        session=thread_id, owner=owner, model=app.state.settings.model)
    config = {"configurable": {"thread_id": checkpoint_thread_id(owner, thread_id)},
              "recursion_limit": app.state.settings.recursion_limit}
    response_text = None

    async for step in graph.astream(graph_input, stream_mode="updates", config=config):
        for node, update in step.items():
            if node == "__interrupt__":
                continue
            for msg in update.get("messages", []):
                if msg.type == "ai":
                    for tc in msg.tool_calls or []:
                        log.info("tool_call", tool=tc["name"], args=tc["args"])
                        yield ToolCallEvent(tool=tc["name"], args=tc["args"])
                    if not msg.tool_calls and msg.content:
                        log.info("response", content=msg.content)
                        response_text = msg.content
                elif msg.type == "tool":
                    log.debug("tool_result", tool=msg.name,
                              result=str(msg.content)[:500])
                    yield ToolResultEvent(tool=msg.name,
                                          result=str(msg.content)[:500])

    # The graph has settled: check for pending approval interrupts.
    state = await graph.aget_state(config)
    approvals = []
    for intr in state.interrupts:
        payload = intr.value if isinstance(intr.value, dict) else {}
        approvals.append(PendingApproval(id=intr.id, command=payload.get("command")))
    if approvals:
        log.info("turn_awaiting_approval", approvals=len(approvals))
        yield AwaitingApprovalOut(approvals=approvals)
    else:
        log.info("turn_complete")
        yield CompleteOut(response=response_text)


def _sse(event: str, data) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _sse_stream(graph, owner: str, thread_id: str, graph_input):
    """Wrap _aiter_turn as an SSE byte stream."""
    try:
        async for item in _aiter_turn(graph, owner, thread_id, graph_input):
            if isinstance(item, (CompleteOut, AwaitingApprovalOut)):
                yield _sse("status", item.model_dump())
            else:
                yield _sse(item.type, item.model_dump())
    except Exception:
        log.exception("turn_failed")
        yield _sse("status", {"status": "error", "detail": "agent turn failed"})


async def _collect_turn(graph, owner: str, thread_id: str, graph_input):
    """Run _aiter_turn to completion, returning (events, status_model)."""
    events, status = [], None
    async for item in _aiter_turn(graph, owner, thread_id, graph_input):
        if isinstance(item, (CompleteOut, AwaitingApprovalOut)):
            status = item
        else:
            events.append(item)
    if status is None:  # defensive: the generator always yields a status
        raise RuntimeError("turn produced no status")
    return events, status.model_copy(update={"events": events})


# ---------------------------------------------------------------- endpoints

@app.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    return HealthOut(status="ok")


@app.post("/token", response_model=TokenOut)
async def issue_token(body: TokenIn,
                      x_api_key: str | None = Header(default=None)) -> TokenOut:
    """Mint a JWT for ``body.sub``, gated by the pre-shared api key."""
    settings = app.state.settings
    if not settings.jwt_secret:
        raise HTTPException(status_code=503,
                            detail="auth not configured (set AGENT_JWT_SECRET)")
    if not settings.api_key or x_api_key != settings.api_key:
        raise HTTPException(status_code=403, detail="invalid api key")
    token, ttl = create_token(body.sub, settings)
    log.info("token_issued", sub=body.sub, ttl=ttl)
    return TokenOut(access_token=token, expires_in=ttl)


@app.post("/sessions", response_model=SessionOut)
async def create_session(owner: str = Depends(get_owner)) -> SessionOut:
    """Generate a fresh thread_id. Sessions are created lazily: the id is just
    a key, and the checkpoint is written on the first message that uses it."""
    thread_id = uuid.uuid4().hex
    log.info("session_created", thread_id=thread_id, owner=owner)
    return SessionOut(thread_id=thread_id)


@app.post("/sessions/{thread_id}/messages", response_model=TurnOut)
async def send_message(thread_id: str, body: MessageIn,
                       owner: str = Depends(get_owner)):
    try:
        _, status = await _collect_turn(app.state.graph, owner, thread_id,
                                        {"messages": [body.message]})
    except Exception:
        log.exception("turn_failed")
        raise HTTPException(status_code=500, detail="agent turn failed")
    return status


@app.post("/sessions/{thread_id}/approvals", response_model=TurnOut)
async def resolve_approvals(thread_id: str, body: ApprovalIn,
                            owner: str = Depends(get_owner)):
    try:
        _, status = await _collect_turn(app.state.graph, owner, thread_id,
                                        Command(resume=body.decisions))
    except Exception:
        log.exception("resume_failed")
        raise HTTPException(status_code=500, detail="resume failed")
    return status


@app.post("/sessions/{thread_id}/messages/stream")
async def send_message_stream(thread_id: str, body: MessageIn,
                              owner: str = Depends(get_owner)) -> StreamingResponse:
    return StreamingResponse(
        _sse_stream(app.state.graph, owner, thread_id, {"messages": [body.message]}),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/sessions/{thread_id}/approvals/stream")
async def resolve_approvals_stream(thread_id: str, body: ApprovalIn,
                                   owner: str = Depends(get_owner)) -> StreamingResponse:
    return StreamingResponse(
        _sse_stream(app.state.graph, owner, thread_id, Command(resume=body.decisions)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)