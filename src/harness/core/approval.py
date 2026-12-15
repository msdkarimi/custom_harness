from enum import StrEnum
from typing import Protocol

from pydantic import JsonValue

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


class ApprovalRequest(HarnessModel):
    """What the user is asked to approve."""

    tool: str # name of the given tool.
    arguments: dict[str, JsonValue] # input arguments for given tool
    subject: str | None = None  # e.g. the command; None: an answer that is remembered covers the whole tool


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