"""Pydantic models for the HTTP API: request bodies and response shapes.

Defining responses as models lets FastAPI validate them, document them in the
OpenAPI schema (``/docs``), and keep the wire format stable.
"""
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------- requests

class MessageIn(BaseModel):
    # Reject empty/blank posts at the door instead of burning a graph run
    # on them. NOTE: wire change vs the pre-model pass-through — blank
    # messages now get 422 instead of a wasted turn.
    message: str = Field(min_length=1)

    @field_validator("message")
    @classmethod
    def _reject_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message must not be blank")
        return v


class ApprovalIn(BaseModel):
    # Maps interrupt id -> approved (true) / denied (false).
    decisions: dict[str, bool]


class TokenIn(BaseModel):
    # Constrained so `sub` is safe as the owner half of the checkpoint key
    # "<owner>:<thread_id>": no ':' (no delimiter collision -> no cross-owner
    # session read), bounded length, no control characters.
    sub: str = Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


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
    approvals: list[PendingApproval] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)


# A turn ends either complete or awaiting approval; discriminated by "status".
# Endpoints use it both as the explicit response_model (OpenAPI schema +
# serialization-time validation) and as the return annotation (typing);
# the overlap is deliberate — the annotation alone would be inferred anyway.
TurnOut = Annotated[Union[CompleteOut, AwaitingApprovalOut], Field(discriminator="status")]
