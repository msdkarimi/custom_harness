import asyncio
import logging
from collections.abc import Iterable

from pydantic import JsonValue

from harness.core import (
    AllowRule,
    ApprovalRequest,
    ApprovalScope,
    Approver,
    Deny,
    PermissionMode,
    RuleStore,
    ToolCallContext,
    ToolResult,
    ToolSpec,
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

    async def check(self, tool: ToolSpec, arguments: dict[str, JsonValue]) -> Deny | None:
        """None means: run it. The order of the checks matters: a refusal comes before any permission."""
        if self._mode is PermissionMode.READ_ONLY and not tool.read_only:
            return Deny(reason="the session is in read-only mode")

        subject = tool.subject(arguments) if tool.subject is not None else None  # raises if the arguments are invalid
        if not tool.needs_approval:
            if tool.read_only:
                return None
            if tool.edits_files and self._mode is PermissionMode.ACCEPT_EDITS:
                return None

        request = ApprovalRequest(tool=tool.name, arguments=arguments, subject=subject)
        async with self._asking:
            # Inside the lock: the answer to the previous question may already cover this call.
            if await self._is_remembered(request):
                return None
            decision = await self._approver.ask(request)
            if isinstance(decision, Deny):
                logger.info("approval: %s denied", tool.name)  # never the arguments: they may be private
                return decision
            logger.info("approval: %s allowed (%s)", tool.name, decision.scope)
            await self._remember(request, decision.scope)
            return None

    async def _is_remembered(self, request: ApprovalRequest) -> bool:
        rules = (*self._session_rules, *await self._store.load())
        return any(rule.covers(request) for rule in rules)

    async def _remember(self, request: ApprovalRequest, scope: ApprovalScope) -> None:
        rule = AllowRule(tool=request.tool, subject=request.subject)
        match scope:
            case ApprovalScope.ONCE:
                pass
            case ApprovalScope.SESSION:
                self._session_rules.append(rule)
            case ApprovalScope.PROJECT:
                await self._store.add(rule)


def guard_tools(tools: Iterable[ToolSpec], gate: PermissionGate) -> tuple[ToolSpec, ...]:
    """Put the gate in front of every handler, so every engine can run a tool with approval."""
    return tuple(_guard(tool, gate) for tool in tools)


def _guard(tool: ToolSpec, gate: PermissionGate) -> ToolSpec:
    async def guarded(arguments: dict[str, JsonValue], ctx: ToolCallContext) -> ToolResult:
        denied = await gate.check(tool, arguments)
        if denied is not None:
            return ToolResult(content=_denied_text(tool.name, denied.reason), is_error=True)
        return await tool.handler(arguments, ctx)

    return tool.model_copy(update={"handler": guarded})


def _denied_text(name: str, reason: str) -> str:
    why = f" Reason: {reason}." if reason else ""
    return (
        f"The call to `{name}` was denied; it did not run.{why} "
        "Do not try to get the same effect another way. Continue without it, or ask the user how to proceed."
    )