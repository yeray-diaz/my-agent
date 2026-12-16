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

import hmac
import json
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import ResponseValidationError
from fastapi.responses import JSONResponse, StreamingResponse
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
    # RFC 9110 §11.1: the auth scheme is case-insensitive ("bearer ..." works
    # too); split rather than prefix-match.
    parts = (authorization or "").split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(status_code=401, detail="missing bearer token")
    sub = verify_token(parts[1], settings)
    if sub is None:
        raise HTTPException(status_code=401, detail="invalid or expired token")
    return sub


@app.exception_handler(ResponseValidationError)
async def response_validation_error(_: Request,
                                    exc: ResponseValidationError) -> JSONResponse:
    # response_model=TurnOut rejected the response at serialization time: a
    # bug in this file, not an agent failure — log it distinctly.
    # NB: don't log exc.errors() itself — ctx/input values may not be
    # JSON-renderable and could raise from inside the handler.
    log.exception("schema_violation", n_errors=len(exc.errors()))
    return JSONResponse(status_code=500,
                        content={"detail": "response schema violation"})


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
                        # Normalize malformed args instead of 500ing the turn.
                        args = tc["args"] if isinstance(tc["args"], dict) \
                            else {"raw": str(tc["args"])}
                        yield ToolCallEvent(tool=tc["name"], args=args)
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
                    yield ToolResultEvent(tool=msg.name,
                                          result=str(msg.content)[:500])

    # The graph has settled: check for pending approval interrupts.
    state = await graph.aget_state(config)
    approvals = []
    for intr in state.interrupts:
        payload = intr.value if isinstance(intr.value, dict) else {}
        cmd = payload.get("command")
        # Coerce rather than 500: keeps the wire a superset of the pre-model
        # pass-through behavior if a future interrupt carries non-str data.
        approvals.append(PendingApproval(
            id=intr.id, command=str(cmd) if cmd is not None else None))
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
    """Wrap _aiter_turn as an SSE byte stream.

    The terminal ``status`` event carries the same payload as the JSON
    endpoints, including the accumulated ``events`` trace. Note that the
    response is already committed to ``200 OK`` once streaming starts, so
    failures are signalled via an error ``status`` event, not an HTTP 500
    (an inherent SSE limitation; the JSON endpoints return real 500s).
    """
    events = []
    try:
        async for item in _aiter_turn(graph, owner, thread_id, graph_input):
            if isinstance(item, (CompleteOut, AwaitingApprovalOut)):
                yield _sse("status",
                           item.model_copy(update={"events": events})
                           .model_dump())
            else:
                events.append(item)
                yield _sse(item.type, item.model_dump())
    except Exception:
        # Deliberately broad: graph-internal ValidationErrors are agent
        # failures, not schema bugs (see send_message).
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
    return HealthOut()


@app.post("/token", response_model=TokenOut)
async def issue_token(body: TokenIn,
                      x_api_key: str | None = Header(default=None)) -> TokenOut:
    """Mint a JWT for ``body.sub``, gated by the pre-shared api key."""
    settings = app.state.settings
    if not settings.jwt_secret:
        raise HTTPException(status_code=503,
                            detail="auth not configured (set AGENT_JWT_SECRET)")
    # Constant-time compare: `==` short-circuits on the first differing byte,
    # which is a timing oracle against a long-lived pre-shared secret.
    if not hmac.compare_digest(x_api_key or "", settings.api_key):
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
                       owner: str = Depends(get_owner)) -> TurnOut:
    try:
        _, status = await _collect_turn(app.state.graph, owner, thread_id,
                                        {"messages": [body.message]})
    except Exception:
        # Deliberately broad: a pydantic ValidationError raised deep inside
        # the graph (e.g. malformed tool-call args from a small model) is an
        # agent failure, not a schema bug — don't mislabel it as one.
        # Serialization failures of response_model are caught by the
        # ResponseValidationError handler above.
        log.exception("turn_failed")
        raise HTTPException(status_code=500, detail="agent turn failed")
    return status


@app.post("/sessions/{thread_id}/approvals", response_model=TurnOut)
async def resolve_approvals(thread_id: str, body: ApprovalIn,
                            owner: str = Depends(get_owner)) -> TurnOut:
    try:
        _, status = await _collect_turn(app.state.graph, owner, thread_id,
                                        Command(resume=body.decisions))
    except Exception:
        # See send_message: graph-internal ValidationErrors are agent
        # failures, not schema bugs.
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
