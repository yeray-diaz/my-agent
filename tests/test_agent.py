"""Integration tests for the agent loop and the approval (interrupt) flow.

These drive the real LangGraph graph and the real tools, but with a fake
model and an in-memory checkpointer, so they are fast, hermetic, and
deterministic (no Ollama, no MongoDB).
"""
from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import agent
from agent import build_graph
from settings import AgentSettings
from fakes import FakeToolModel, final_answer, tool_call

pytestmark = pytest.mark.integration


def make_graph(responses):
    settings = AgentSettings()
    model = FakeToolModel(responses=responses)
    return build_graph(settings, model=model, checkpointer=InMemorySaver())


def drive(graph, config, graph_input):
    """Stream the graph until it settles (completes or pauses)."""
    for _ in graph.stream(graph_input, stream_mode="updates", config=config):
        pass


def test_system_prompt_reflects_patched_workspace(workspace):
    # Regression: the system prompt used to be frozen at import time from a
    # by-value WORKSPACE copy, ignoring monkeypatched tools.WORKSPACE.
    prompt = agent.system_prompt()
    assert str(workspace) in prompt


def test_tool_loop_ends_with_final_answer(workspace, monkeypatch):
    monkeypatch.setattr(agent, "AUTO_YES", True)
    graph = make_graph([
        tool_call("list_dir", {"path": "."}),
        final_answer("All done."),
    ])
    config = {"configurable": {"thread_id": "t-loop"}}
    drive(graph, config, {"messages": [("user", "list the dir")]})

    state = graph.get_state(config)
    assert not state.interrupts
    final = state.values["messages"][-1]
    assert final.type == "ai"
    assert final.content == "All done."


def test_approval_flow_pause_and_resume(workspace, monkeypatch):
    monkeypatch.setattr(agent, "AUTO_YES", False)
    graph = make_graph([
        tool_call("run_command", {"command": "echo approved-hi"}),
        final_answer("The command printed approved-hi."),
    ])
    config = {"configurable": {"thread_id": "t-approve"}}

    # First leg pauses on the interrupt.
    drive(graph, config, {"messages": [("user", "run echo approved-hi")]})
    state = graph.get_state(config)
    assert state.interrupts, "graph should pause on the command interrupt"
    interrupt = state.interrupts[0]
    assert interrupt.value["command"] == "echo approved-hi"

    # Approve and resume; the graph finishes.
    drive(graph, config, Command(resume={interrupt.id: True}))
    state = graph.get_state(config)
    assert not state.interrupts
    assert state.values["messages"][-1].content == "The command printed approved-hi."


def test_approval_flow_denied(workspace, monkeypatch):
    monkeypatch.setattr(agent, "AUTO_YES", False)
    graph = make_graph([
        tool_call("run_command", {"command": "echo nope"}),
        final_answer("Okay, I won't run it."),
    ])
    config = {"configurable": {"thread_id": "t-deny"}}

    drive(graph, config, {"messages": [("user", "run echo nope")]})
    interrupt = graph.get_state(config).interrupts[0]

    # Deny: the tool returns the denial message instead of executing.
    drive(graph, config, Command(resume={interrupt.id: False}))
    state = graph.get_state(config)
    assert not state.interrupts

    tool_messages = [m for m in state.values["messages"] if m.type == "tool"]
    assert any("did not approve" in m.content for m in tool_messages)