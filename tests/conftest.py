"""Shared pytest fixtures."""
from __future__ import annotations

import pytest

import agent


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Point the agent's workspace at an isolated temp directory.

    The tool implementations resolve paths against ``agent.WORKSPACE``; this
    fixture repoints it at ``tmp_path`` so file tests never touch the real
    project. Returns the temp path.
    """
    monkeypatch.setattr(agent, "WORKSPACE", tmp_path)
    return tmp_path