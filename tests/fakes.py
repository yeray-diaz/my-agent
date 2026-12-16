"""Test doubles shared across tests."""
from __future__ import annotations

from typing import Any, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeToolModel(BaseChatModel):
    """A deterministic chat model that replays canned responses.

    Used to drive the agent loop in tests without calling a real LLM. Each
    ``_generate`` call returns the next response in ``responses`` (the last one
    repeats if the loop runs long). The first response is typically an
    ``AIMessage`` with ``tool_calls``; a later one is the final answer.
    """

    responses: List[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-tool"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolModel":
        # The agent binds tools to the model; we don't need them, just return
        # ourselves so binding is a no-op.
        return self

    def _generate(self, messages: List[BaseMessage],
                  stop: Optional[List[str]] = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        i = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[i])])


def tool_call(name: str, args: dict, id: str = "call_1") -> AIMessage:
    """An AIMessage that requests a single tool call."""
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": id, "type": "tool_call"}
    ])


def final_answer(text: str) -> AIMessage:
    """An AIMessage with no tool calls (ends the loop)."""
    return AIMessage(content=text)