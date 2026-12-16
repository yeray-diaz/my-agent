"""Integration tests for JWT auth and per-session ownership isolation.

Auth is enabled per-test by setting AGENT_JWT_SECRET / AGENT_API_KEY before the
server lifespan runs. The graph is hermetic (fake model + in-memory
checkpointer), so these stay fast and deterministic.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from unittest.mock import patch

import jwt

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

import server
from agent import build_graph
from auth import checkpoint_thread_id
from schemas import TokenIn
from settings import AgentSettings
from fakes import FakeToolModel, final_answer
from pydantic import ValidationError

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


def test_token_disabled_without_secret(monkeypatch, tmp_path):
    # jwt_secret empty -> /token refuses to mint (auth not configured).
    # chdir to an empty dir first: settings read a relative .env, so a
    # developer's local AGENT_JWT_SECRET in .env can't break this test.
    monkeypatch.chdir(tmp_path)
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

        r1 = client.post("/sessions/shared/messages",
                         json={"message": "alice-msg"}, headers=ah)
        r2 = client.post("/sessions/shared/messages",
                         json={"message": "bob-msg"}, headers=bh)
        # Assert statuses so a failure is diagnosable, not an obscure
        # EmptyDataError from get_state below.
        assert r1.status_code == 200
        assert r2.status_code == 200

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


# ---------------------------------------------------------------- key safety

def test_checkpoint_thread_id_injective():
    # owner can never contain ':' (TokenIn pattern), so the key composition
    # is injective: the collision case ('svc', 'finance:acct') vs
    # ('svc:finance', 'acct') is impossible — the latter owner is rejected
    # at mint time.
    assert checkpoint_thread_id("svc", "finance:acct") == "svc:finance:acct"
    assert checkpoint_thread_id("alice", "shared") != \
        checkpoint_thread_id("bob", "shared")


def test_sub_pattern_rejects_delimiter_and_blanks():
    for bad in ("", "svc:finance", "a" * 65, "with space", "new\nline"):
        with pytest.raises(ValidationError):
            TokenIn(sub=bad)


# ---------------------------------------------------------------- token lifecycle

def test_expired_token_rejected(auth_env):
    with auth_client([final_answer("x")]) as client:
        # Mint an already-expired token directly — settings refuse a negative
        # TTL (good), so create_token can't produce one.
        now = int(time.time())
        expired = jwt.encode({"sub": "alice", "iat": now - 7200,
                              "exp": now - 3600},
                             SECRET, algorithm="HS256")
        r = client.post("/sessions/expired/messages",
                        json={"message": "hi"},
                        headers=bearer(expired))
        assert r.status_code == 401


def test_weak_secret_rejected_at_config():
    # < 32 bytes must fail at config time, not at first request.
    with pytest.raises(ValidationError):
        AgentSettings(jwt_secret="short", api_key=API_KEY)


def test_secret_without_api_key_fails_at_config(monkeypatch, tmp_path):
    # jwt_secret set + api_key empty is a silent-outage combo: refuse it.
    # chdir keeps a local .env from supplying AGENT_API_KEY.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_JWT_SECRET", SECRET)
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        AgentSettings()


# ---------------------------------------------------------------- header parsing

def test_bearer_scheme_case_insensitive(auth_env):
    with auth_client([final_answer("x")]) as client:
        token = mint(client, "alice")
        r = client.post("/sessions/case/messages",
                        json={"message": "hi"},
                        headers={"Authorization": f"bearer {token}"})
        assert r.status_code == 200


def test_malformed_auth_header_rejected(auth_env):
    with auth_client([final_answer("x")]) as client:
        for header in ("", "Bearer", "Token abc", "bearer", "Basic abc"):
            r = client.post("/sessions/malformed/messages",
                            json={"message": "hi"},
                            headers={"Authorization": header})
            assert r.status_code == 401