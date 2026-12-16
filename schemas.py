"""Pydantic models for the HTTP API: request bodies and response shapes.

Defining responses as models lets FastAPI validate them, document them in the
OpenAPI schema (``/docs``), and keep the wire format stable.
"""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- requests

class MessageIn(BaseModel):
    message: str


class ApprovalIn(BaseModel):
    # Maps interrupt id -> approved (true) / denied (false).
    decisions: dict[str, bool]


class TokenIn(BaseModel):
    sub: str  # the identity (owner) the token is minted for


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


# ---------------------------------------------------------------- events

class ToolCallEvent(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    tool: str
    args: dict


class ToolResultEvent(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool: str
    result: str


# A stream event is either a tool call or its result; discriminated by "type".
Event = Annotated[Union[ToolCallEvent, ToolResultEvent], Field(discriminator="type")]


# ---------------------------------------------------------------- responses

class HealthOut(BaseModel):
    status: Literal["ok"]


class SessionOut(BaseModel):
    thread_id: str


class PendingApproval(BaseModel):
    id: str
    command: str | None = None


class CompleteOut(BaseModel):
    status: Literal["complete"] = "complete"
    response: str | None = None
    events: list[Event] = []


class AwaitingApprovalOut(BaseModel):
    status: Literal["awaiting_approval"] = "awaiting_approval"
    approvals: list[PendingApproval]
    events: list[Event] = []


# A turn ends either complete or awaiting approval; discriminated by "status".
TurnOut = Annotated[Union[CompleteOut, AwaitingApprovalOut], Field(discriminator="status")]