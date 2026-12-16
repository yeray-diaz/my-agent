"""Integration tests for the FastAPI server.

The lifespan is driven with a fake model and an in-memory checkpointer (by
patching ``server.build_graph``), so the HTTP layer, the agent loop, and the
approval flow are all exercised without Ollama or MongoDB.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

import server
from agent import build_graph
from auth import DEV_OWNER, checkpoint_thread_id
from settings import AgentSettings
from fakes import FakeToolModel, final_answer, tool_call

pytestmark = pytest.mark.integration


def parse_sse(body: bytes) -> list[dict]:
    """Parse an SSE body into [{"event": ..., "data": ...}, ...]."""
    events = []
    for block in body.decode().split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event = data = None
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if event is not None:
            events.append({"event": event, "data": data})
    return events


def stream_post(client, url, payload):
    """POST via the streaming client and return the parsed SSE events."""
    with client.stream("POST", url, json=payload) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = b"".join(resp.iter_bytes())
    return parse_sse(body)


@contextmanager
def client_with(responses):
    """A TestClient whose lifespan builds a hermetic fake-model graph."""
    graph = build_graph(
        AgentSettings(),
        model=FakeToolModel(responses=responses),
        checkpointer=InMemorySaver(),
    )
    with patch("server.build_graph", return_value=graph):
        with TestClient(server.app) as client:
            yield client


def test_health():
    with client_with([final_answer("unused")]) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


def test_create_session():
    with client_with([final_answer("unused")]) as client:
        resp = client.post("/sessions")
        assert resp.status_code == 200
        body = resp.json()
        assert "thread_id" in body
        assert len(body["thread_id"]) == 32  # uuid4().hex


def test_blank_messages_rejected_with_422():
    with client_with([final_answer("OK")]) as client:
        for blank in ("", "   ", "\n\t"):
            r = client.post("/sessions/srv-blank/messages",
                            json={"message": blank})
            assert r.status_code == 422


def test_message_completes_without_tools():
    with client_with([final_answer("OK")]) as client:
        resp = client.post("/sessions/srv-1/messages",
                           json={"message": "say OK"})
        body = resp.json()
        assert body["status"] == "complete"
        assert body["response"] == "OK"
        # Exact wire shape: pins the discriminated-union round trip, so a
        # field dropped by the union serializer fails here.
        assert set(body) == {"status", "response", "events"}
        assert body["events"] == []


def test_message_then_approval_completes(workspace, monkeypatch):
    monkeypatch.setenv("AGENT_AUTO_YES", "false")
    with client_with([
        tool_call("run_command", {"command": "echo srv-hi"}),
        final_answer("It printed srv-hi."),
    ]) as client:
        # 1. send a message that needs a command -> pauses for approval
        first = client.post("/sessions/srv-2/messages",
                            json={"message": "run echo srv-hi"}).json()
        assert first["status"] == "awaiting_approval"
        assert set(first) == {"status", "approvals", "events"}
        interrupt = first["approvals"][0]
        assert set(interrupt) == {"id", "command"}
        assert interrupt["command"] == "echo srv-hi"
        # Exact shape of the Event union member (discriminated by "type").
        assert first["events"][0] == {
            "type": "tool_call",
            "tool": "run_command",
            "args": {"command": "echo srv-hi"},
        }

        # 2. approve -> resumes and completes
        second = client.post("/sessions/srv-2/approvals",
                             json={"decisions": {interrupt["id"]: True}}).json()
        assert second["status"] == "complete"
        assert set(second) == {"status", "response", "events"}
        assert "srv-hi" in second["response"]
        # The tool result came back as a tool_result event.
        result_event = second["events"][0]
        assert result_event["type"] == "tool_result"
        assert result_event["tool"] == "run_command"
        assert "exit code: 0" in result_event["result"]
        assert "srv-hi" in result_event["result"]


def test_session_state_persists_across_messages(workspace, monkeypatch):
    # AUTO_YES=True so no interrupt; two messages on the same thread.
    monkeypatch.setenv("AGENT_AUTO_YES", "true")
    with client_with([
        tool_call("list_dir", {"path": "."}),
        final_answer("First turn done."),
    ]) as client:
        client.post("/sessions/srv-3/messages", json={"message": "list"})
        # The same thread should now have history in its checkpoint. Auth is
        # disabled here, so the owner is DEV_OWNER and the checkpoint is
        # namespaced under it.
        state = server.app.state.graph.get_state(
            {"configurable": {"thread_id": checkpoint_thread_id(DEV_OWNER, "srv-3")}})
        types = [m.type for m in state.values["messages"]]
        assert types.count("human") >= 1
        assert "ai" in types


# ---------------------------------------------------------------- SSE

def test_message_stream_sse(workspace, monkeypatch):
    monkeypatch.setenv("AGENT_AUTO_YES", "true")
    with client_with([
        tool_call("list_dir", {"path": "."}),
        final_answer("streamed OK"),
    ]) as client:
        events = stream_post(client, "/sessions/sse-1/messages/stream",
                             {"message": "list"})
        kinds = [e["event"] for e in events]
        assert "tool_call" in kinds
        assert "tool_result" in kinds
        status = events[-1]
        assert status["event"] == "status"
        assert status["data"]["status"] == "complete"
        assert status["data"]["response"] == "streamed OK"
        # The terminal status carries the full event trace, same as the
        # JSON path (regression: it used to arrive with events: []).
        data_kinds = [e["type"] for e in status["data"]["events"]]
        assert "tool_call" in data_kinds
        assert "tool_result" in data_kinds


def test_approval_stream_sse(workspace, monkeypatch):
    monkeypatch.setenv("AGENT_AUTO_YES", "false")
    with client_with([
        tool_call("run_command", {"command": "echo sse-hi"}),
        final_answer("It printed sse-hi."),
    ]) as client:
        # 1. stream a message that needs approval -> pauses.
        events = stream_post(client, "/sessions/sse-2/messages/stream",
                             {"message": "run echo sse-hi"})
        status = events[-1]["data"]
        assert status["status"] == "awaiting_approval"
        approval = status["approvals"][0]
        assert approval["command"] == "echo sse-hi"

        # 2. stream the approval -> resumes and completes.
        events2 = stream_post(client, "/sessions/sse-2/approvals/stream",
                              {"decisions": {approval["id"]: True}})
        kinds2 = [e["event"] for e in events2]
        assert "tool_result" in kinds2
        status2 = events2[-1]["data"]
        assert status2["status"] == "complete"
        assert "sse-hi" in status2["response"]
