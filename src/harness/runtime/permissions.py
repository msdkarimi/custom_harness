import asyncio
import logging
import time
from collections.abc import Iterable

from pydantic import JsonValue

from harness.core import (
    AllowRule,
    ApprovalRecord,
    ApprovalRequest,
    ApprovalScope,
    Approver,
    Deny,
    PermissionMode,
    RuleStore,
    ToolCallContext,
    ToolResult,
    ToolSpec,
    run_handler,
)

logger = logging.getLogger(__name__)


class PermissionGate:
    """Decides whether a tool call may run. One per session."""

    def __init__(self, mode: PermissionMode, *, approver: Approver, store: RuleStore) -> None:
        self._mode = mode
        self._approver = approver
        self._store = store
        self._session_rules: list[AllowRule] = []
        self._asking = asyncio.Lock()  # tools can run in parallel; the user answers one question at a time

    async def check(self,
                    tool: ToolSpec,
                    arguments: dict[str, JsonValue],
                    *,
                    agent: str | None = None,) -> ApprovalRecord | None:
        """The decision, or None when the tool needs no approval. A refusal comes before any permission."""
        if self._mode is PermissionMode.READ_ONLY and not tool.read_only:
            return ApprovalRecord(allowed=False, source="mode", reason="the session is in read-only mode")

        subject = tool.subject(arguments) if tool.subject is not None else None  # raises if the arguments are invalid
        if not tool.needs_approval:
            if tool.read_only:
                return None
            if tool.edits_files and self._mode is PermissionMode.ACCEPT_EDITS:
                return ApprovalRecord(allowed=True, source="mode")

        request = ApprovalRequest(tool=tool.name, arguments=arguments, subject=subject, agent=agent)
        started = time.monotonic()  # before the lock: waiting behind another question counts too
        async with self._asking:
            record = await self._decide(tool, request)
        record = record.model_copy(update={"waited_ms": round((time.monotonic() - started) * 1000)})
        # Never the arguments or the reason: they may be private.
        logger.info("approval: %s allowed=%s source=%s", tool.name, record.allowed, record.source)
        return record

    async def _decide(self, tool: ToolSpec, request: ApprovalRequest) -> ApprovalRecord:
        # Runs inside the lock: the answer to the previous question may already cover this call.
        if any(rule.covers(request) for rule in self._session_rules):
            return ApprovalRecord(allowed=True, source="session_rule")
        if any(rule.covers(request) for rule in await self._store.load()):
            return ApprovalRecord(allowed=True, source="project_rule")

        if tool.preview is not None:
            request = request.model_copy(update={"preview": await tool.preview(request.arguments)})

        decision = await self._approver.ask(request)
        if isinstance(decision, Deny):
            return ApprovalRecord(allowed=False, source="user", reason=decision.reason)
        await self._remember(request, decision.scope)
        return ApprovalRecord(allowed=True, source="user", scope=decision.scope)

    async def _remember(self, request: ApprovalRequest, scope: ApprovalScope) -> None:
        rule = AllowRule(tool=request.tool, subject=request.subject)
        match scope:
            case ApprovalScope.ONCE:
                pass
            case ApprovalScope.SESSION:
                self._session_rules.append(rule)
            case ApprovalScope.PROJECT:
                await self._store.add(rule)

def guard_tools(tools: Iterable[ToolSpec], gate: PermissionGate, *, agent: str | None = None) -> tuple[ToolSpec, ...]:
    """Put the gate in front of every handler, so every engine can run a tool with approval.

    `agent` names the subagent that gets the tools, so the user sees who is asking.
    """
    return tuple(_guard(tool, gate, agent) for tool in tools)


def _guard(tool: ToolSpec, gate: PermissionGate, agent: str | None) -> ToolSpec:
    async def guarded(arguments: dict[str, JsonValue], ctx: ToolCallContext) -> ToolResult:
        record = await gate.check(tool, arguments, agent=agent)
        if record is not None and not record.allowed:
            return ToolResult(content=_denied_text(tool.name, record.reason), is_error=True, approval=record)
        result = await run_handler(tool, arguments, ctx)  # a tool that crashes keeps its record too
        return result.model_copy(update={"approval": record})

    return tool.model_copy(update={"handler": guarded})


def _denied_text(name: str, reason: str) -> str:
    why = f" Reason: {reason}." if reason else ""
    return (
        f"The call to `{name}` was denied; it did not run.{why} "
        "Do not try to get the same effect another way. Continue without it, or ask the user how to proceed."
    )