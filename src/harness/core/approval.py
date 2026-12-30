from enum import StrEnum
from typing import Literal, Protocol

from pydantic import Field, JsonValue

from harness.core.model import HarnessModel


class PermissionMode(StrEnum):
    """How much a session may do without asking."""

    READ_ONLY = "read_only"  # tools that change anything are refused
    DEFAULT = "default"  # reading is free, everything else asks
    ACCEPT_EDITS = "accept_edits"  # like default, but file edits are free too


class ApprovalScope(StrEnum):
    """How long an "allow" lasts."""

    ONCE = "once"
    SESSION = "session"
    PROJECT = "project"

class ApprovalRecord(HarnessModel):
    """How a tool call got past the gate, or why it did not. Logged with the result, never sent to the model."""

    allowed: bool
    source: Literal["user", "session_rule", "project_rule", "mode"]  # who decided
    scope: ApprovalScope | None = None  # how long the user's "allow" lasts
    reason: str = ""  # why it was denied
    waited_ms: int = Field(default=0, ge=0)  # time the call stood still for the user

class ApprovalRequest(HarnessModel):
    """What the user is asked to approve."""

    tool: str # name of the given tool.
    arguments: dict[str, JsonValue] # input arguments for given tool
    subject: str | None = None  # e.g. the command; None: an answer that is remembered covers the whole tool
    agent: str | None = None  # the subagent that wants the call; None: the main agent
    preview: str | None = None  # what the call will change, e.g. a diff; each client shows it in its own way


class Allow(HarnessModel):
    scope: ApprovalScope = ApprovalScope.ONCE


class Deny(HarnessModel):
    reason: str = ""  # shown to the model, so it can try something else


type ApprovalDecision = Allow | Deny


class Approver(Protocol):
    """This is port: ask a human."""

    async def ask(self, request: ApprovalRequest) -> ApprovalDecision: ...


class AllowRule(HarnessModel):
    """A remembered "allow". The subject must match exactly: "git status" does not cover "git status; rm x"."""

    tool: str
    subject: str | None = None  # None: every call of the tool

    def covers(self, request: ApprovalRequest) -> bool:
        # to check if approval is already responded or not.
        return self.tool == request.tool and self.subject in (None, request.subject)


class RuleStore(Protocol):
    """Port: the rules the user saved for this project."""

    async def load(self) -> tuple[AllowRule, ...]: ...

    async def add(self, rule: AllowRule) -> None: ...