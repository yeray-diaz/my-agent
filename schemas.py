"""Pydantic models for the HTTP API: request bodies and response shapes.

Defining responses as models lets FastAPI validate them, document them in the
OpenAPI schema (``/docs``), and keep the wire format stable.
"""
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- requests

class MessageIn(BaseModel):
    message: str


class ApprovalIn(BaseModel):
    # Maps interrupt id -> approved (true) / denied (false).
    decisions: dict[str, bool]


# ---------------------------------------------------------------- events

class ToolCallEvent(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    tool: str
    args: dict[str, Any]


class ToolResultEvent(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    # ToolMessage.name is Optional[str], so a result may be unnamed; keep
    # the wire format a superset of the pre-model behavior (raw pass-through).
    tool: str | None
    result: str


# A stream event is either a tool call or its result; discriminated by "type".
Event = Annotated[Union[ToolCallEvent, ToolResultEvent], Field(discriminator="type")]


# ---------------------------------------------------------------- responses

class HealthOut(BaseModel):
    status: Literal["ok"] = "ok"


class SessionOut(BaseModel):
    thread_id: str


class PendingApproval(BaseModel):
    id: str
    # The only interrupt producer (agent.run_command) passes the shell command
    # from the typed tool arg, so this is always a str (or absent).
    command: str | None = None


class CompleteOut(BaseModel):
    status: Literal["complete"] = "complete"
    response: str | None = None
    events: list[Event] = Field(default_factory=list)


class AwaitingApprovalOut(BaseModel):
    status: Literal["awaiting_approval"] = "awaiting_approval"
    approvals: list[PendingApproval]
    events: list[Event] = Field(default_factory=list)


# A turn ends either complete or awaiting approval; discriminated by "status".
TurnOut = Annotated[Union[CompleteOut, AwaitingApprovalOut], Field(discriminator="status")]
