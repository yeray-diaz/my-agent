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

Run with:
  uv run --project my-agent uvicorn server:app --app-dir my-agent --port 8000
"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel

import langgraph_agent
from langgraph_agent import build_graph
from logging_config import setup_logging
from settings import AgentSettings

log = structlog.get_logger()


# ---------------------------------------------------------------- requests

class MessageIn(BaseModel):
    message: str


class ApprovalIn(BaseModel):
    # Maps interrupt id -> approved (true) / denied (false).
    decisions: dict[str, bool]


# ---------------------------------------------------------------- app setup

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = AgentSettings()
    setup_logging(settings.log_format, settings.log_level)
    langgraph_agent.AUTO_YES = settings.auto_yes
    app.state.settings = settings
    app.state.graph = build_graph(settings)
    log.info("server_start", model=settings.model,
             checkpointer=f"{settings.mongodb_uri}/{settings.mongodb_db}",
             auto_yes=settings.auto_yes)
    yield


app = FastAPI(title="Qwen4 Agent", version="0.1.0", lifespan=lifespan)


# ---------------------------------------------------------------- core

def run_until_settled(graph, thread_id: str, graph_input):
    """Run the graph until it completes or pauses on an interrupt.

    Returns ``(response_text, events, pending_approvals)``.
    """
    settings = app.state.settings
    config = {"configurable": {"thread_id": thread_id},
              "recursion_limit": settings.recursion_limit}
    events: list[dict] = []
    response_text = None

    for step in graph.stream(graph_input, stream_mode="updates", config=config):
        for node, update in step.items():
            if node == "__interrupt__":
                continue
            for msg in update.get("messages", []):
                if msg.type == "ai":
                    for tc in msg.tool_calls or []:
                        log.info("tool_call", tool=tc["name"], args=tc["args"])
                        events.append({"type": "tool_call", "tool": tc["name"],
                                       "args": tc["args"]})
                    if not msg.tool_calls and msg.content:
                        log.info("response", content=msg.content)
                        response_text = msg.content
                elif msg.type == "tool":
                    log.debug("tool_result", tool=msg.name,
                              result=str(msg.content)[:500])
                    events.append({"type": "tool_result", "tool": msg.name,
                                   "result": str(msg.content)[:500]})

    approvals = []
    for intr in graph.get_state(config).interrupts:
        payload = intr.value if isinstance(intr.value, dict) else {}
        approvals.append({"id": intr.id, "command": payload.get("command")})
    return response_text, events, approvals


def result_payload(response_text, events, approvals) -> dict:
    if approvals:
        return {"status": "awaiting_approval", "approvals": approvals,
                "events": events}
    return {"status": "complete", "response": response_text, "events": events}


def _bind(session_id: str) -> None:
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(session=session_id,
                                           model=app.state.settings.model)


# ---------------------------------------------------------------- endpoints

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/sessions")
def create_session() -> dict:
    """Generate a fresh thread_id. Sessions are created lazily: the id is just
    a key, and the checkpoint is written on the first message that uses it."""
    thread_id = uuid.uuid4().hex
    log.info("session_created", thread_id=thread_id)
    return {"thread_id": thread_id}


@app.post("/sessions/{thread_id}/messages")
def send_message(thread_id: str, body: MessageIn) -> dict:
    _bind(thread_id)
    try:
        response_text, events, approvals = run_until_settled(
            app.state.graph, thread_id, {"messages": [body.message]})
    except Exception:
        log.exception("turn_failed")
        raise HTTPException(status_code=500, detail="agent turn failed")
    log.info("turn_awaiting_approval" if approvals else "turn_complete",
             events=len(events), approvals=len(approvals))
    return result_payload(response_text, events, approvals)


@app.post("/sessions/{thread_id}/approvals")
def resolve_approvals(thread_id: str, body: ApprovalIn) -> dict:
    _bind(thread_id)
    try:
        response_text, events, approvals = run_until_settled(
            app.state.graph, thread_id, Command(resume=body.decisions))
    except Exception:
        log.exception("resume_failed")
        raise HTTPException(status_code=500, detail="resume failed")
    log.info("turn_awaiting_approval" if approvals else "turn_complete",
             events=len(events), approvals=len(approvals))
    return result_payload(response_text, events, approvals)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)