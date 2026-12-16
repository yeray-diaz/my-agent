"""Integration tests for JWT auth and per-session ownership isolation.

Auth is enabled per-test by setting AGENT_JWT_SECRET / AGENT_API_KEY before the
server lifespan runs. The graph is hermetic (fake model + in-memory
checkpointer), so these stay fast and deterministic.
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

import server
from agent import build_graph
from auth import checkpoint_thread_id
from settings import AgentSettings
from fakes import FakeToolModel, final_answer

pytestmark = pytest.mark.integration

API_KEY = "test-api-key"
# >= 32 bytes so PyJWT doesn't warn about a short HMAC key (RFC 7518 §3.2).
SECRET = "test-jwt-secret-0123456789abcdef0123456789"


@contextmanager
def auth_client(responses):
    """A TestClient with a hermetic graph (call after auth env is set)."""
    graph = build_graph(
        AgentSettings(),
        model=FakeToolModel(responses=responses),
        checkpointer=InMemorySaver(),
    )
    with patch("server.build_graph", return_value=graph):
        with TestClient(server.app) as client:
            yield client


@pytest.fixture
def auth_env(monkeypatch):
    """Turn auth on for the server lifespan."""
    monkeypatch.setenv("AGENT_JWT_SECRET", SECRET)
    monkeypatch.setenv("AGENT_API_KEY", API_KEY)


def mint(client, sub):
    """Mint a token for ``sub`` and return it (asserting success)."""
    resp = client.post("/token", json={"sub": sub},
                       headers={"X-API-Key": API_KEY})
    assert resp.status_code == 200
    return resp.json()["access_token"]


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------- token issuing

def test_token_requires_valid_api_key(auth_env):
    with auth_client([final_answer("x")]) as client:
        # no api key -> 403
        assert client.post("/token", json={"sub": "alice"}).status_code == 403
        # wrong api key -> 403
        r = client.post("/token", json={"sub": "alice"},
                        headers={"X-API-Key": "wrong"})
        assert r.status_code == 403
        # correct api key -> 200 + a usable token
        r = client.post("/token", json={"sub": "alice"},
                        headers={"X-API-Key": API_KEY})
        assert r.status_code == 200
        body = r.json()
        assert body["token_type"] == "bearer"
        assert body["access_token"]
        assert body["expires_in"] > 0


def test_token_disabled_without_secret(monkeypatch):
    # jwt_secret empty -> /token refuses to mint (auth not configured).
    monkeypatch.delenv("AGENT_JWT_SECRET", raising=False)
    monkeypatch.setenv("AGENT_API_KEY", API_KEY)
    with auth_client([final_answer("x")]) as client:
        r = client.post("/token", json={"sub": "alice"},
                        headers={"X-API-Key": API_KEY})
        assert r.status_code == 503


# ---------------------------------------------------------------- endpoint protection

def test_protected_endpoints_require_token(auth_env):
    with auth_client([final_answer("x")]) as client:
        # no Authorization header -> 401
        r = client.post("/sessions/abc/messages", json={"message": "hi"})
        assert r.status_code == 401
        # garbage token -> 401
        r = client.post("/sessions/abc/messages", json={"message": "hi"},
                        headers={"Authorization": "Bearer not-a-real-token"})
        assert r.status_code == 401
        # /sessions is protected too
        assert client.post("/sessions").status_code == 401


def test_valid_token_grants_access(auth_env):
    with auth_client([final_answer("hello")]) as client:
        token = mint(client, "alice")
        r = client.post("/sessions/abc/messages", json={"message": "hi"},
                        headers=bearer(token))
        assert r.status_code == 200
        assert r.json()["status"] == "complete"


# ---------------------------------------------------------------- isolation

def test_sessions_isolated_between_owners(auth_env):
    # Two owners reuse the SAME public thread_id; their checkpoints must stay
    # separate (namespaced by owner), so neither can see the other's history.
    with auth_client([final_answer("alice-ack"), final_answer("bob-ack")]) as client:
        ah = bearer(mint(client, "alice"))
        bh = bearer(mint(client, "bob"))

        client.post("/sessions/shared/messages",
                    json={"message": "alice-msg"}, headers=ah)
        client.post("/sessions/shared/messages",
                    json={"message": "bob-msg"}, headers=bh)

        graph = server.app.state.graph
        alice_msgs = graph.get_state(
            {"configurable": {"thread_id": checkpoint_thread_id("alice", "shared")}}
        ).values["messages"]
        bob_msgs = graph.get_state(
            {"configurable": {"thread_id": checkpoint_thread_id("bob", "shared")}}
        ).values["messages"]

        def human_texts(msgs):
            return [str(m.content) for m in msgs if m.type == "human"]

        assert human_texts(alice_msgs) == ["alice-msg"]
        assert human_texts(bob_msgs) == ["bob-msg"]