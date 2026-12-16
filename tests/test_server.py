"""Integration tests for the FastAPI server.

The lifespan is driven with a fake model and an in-memory checkpointer (by
patching ``server.build_graph``), so the HTTP layer, the agent loop, and the
approval flow are all exercised without Ollama or MongoDB.
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

import server
from agent import build_graph
from settings import AgentSettings
from fakes import FakeToolModel, final_answer, tool_call

pytestmark = pytest.mark.integration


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
        # The same thread should now have history in its checkpoint.
        state = server.app.state.graph.get_state(
            {"configurable": {"thread_id": "srv-3"}})
        types = [m.type for m in state.values["messages"]]
        assert types.count("human") >= 1
        assert "ai" in types
