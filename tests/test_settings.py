"""Unit tests for settings.py (Pydantic configuration)."""
from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

from settings import AgentSettings


@pytest.fixture(autouse=True)
def _clean_agent_env(monkeypatch):
    """Remove any ambient AGENT_* vars so defaults are deterministic."""
    for key in list(os.environ):
        if key.startswith("AGENT_"):
            # raising=False: delete if present, never error. (delenv has no
            # `optional` kwarg; that was a bug that only surfaced when an
            # AGENT_* var was actually set, e.g. in CI.)
            monkeypatch.delenv(key, raising=False)


def test_defaults():
    s = AgentSettings()
    assert s.model == "qwen4:35b-a3b-dflash2-nvfp4"
    assert s.ollama_host == "http://localhost:11434"
    assert s.think is True
    assert s.auto_yes is False
    assert s.num_ctx == 32_768
    assert s.recursion_limit == 60
    assert s.mongodb_uri == "mongodb://localhost:27017"
    assert s.mongodb_db == "my_agent"
    assert s.log_format == "console"
    assert s.log_level == "INFO"


def test_env_override(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "some-other-model")
    monkeypatch.setenv("AGENT_MONGODB_DB", "prod_agents")
    s = AgentSettings()
    assert s.model == "some-other-model"
    assert s.mongodb_db == "prod_agents"


def test_bool_coercion(monkeypatch):
    monkeypatch.setenv("AGENT_THINK", "false")
    monkeypatch.setenv("AGENT_AUTO_YES", "true")
    s = AgentSettings()
    assert s.think is False
    assert s.auto_yes is True


@pytest.mark.parametrize("raw,expected", [
    ("127.0.0.1:11434", "http://127.0.0.1:11434"),   # bare host:port
    ("localhost:11434/", "http://localhost:11434"),   # trailing slash stripped
    ("https://ollama.example.com", "https://ollama.example.com"),  # kept as-is
])
def test_host_normalization(monkeypatch, raw, expected):
    monkeypatch.setenv("AGENT_OLLAMA_HOST", raw)
    assert AgentSettings().ollama_host == expected


def test_negative_num_ctx_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_NUM_CTX", "-5")
    with pytest.raises(ValidationError):
        AgentSettings()


def test_bad_log_level_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_LOG_LEVEL", "BOGUS")
    with pytest.raises(ValidationError):
        AgentSettings()


def test_bad_log_format_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_LOG_FORMAT", "xml")
    with pytest.raises(ValidationError):
        AgentSettings()