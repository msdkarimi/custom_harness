from collections.abc import Iterable, Sequence

from harness.core import HarnessModel, Message, Role, ToolCall

INTERRUPTED_TOOL_RESULT = "Tool execution was interrupted (tool `{name}` was not executed)."

class RepairReport(HarnessModel):
    """The repaired history and what was changed to get it."""

    messages: tuple[Message, ...]
    inserted: int = 0
    duplicates_removed: int = 0
    stripped_ids: tuple[str | None, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.inserted or self.duplicates_removed or self.stripped_ids)

def _opens_run(message: Message) -> bool:
    return message.role is Role.ASSISTANT and bool(message.tool_calls)

def _placeholders(calls: Iterable[ToolCall], answered: set[str | None]) -> list[Message]:
    return [
        Message(
            role=Role.TOOL,
            content=INTERRUPTED_TOOL_RESULT.format(name=call.name),
            tool_call_id=call.id,
            is_error=True,
        )
        for call in calls
        if call.id not in answered
    ]

def _dedup(messages: tuple[Message, ...]) -> tuple[tuple[Message, ...], int]:
    """Within each run, keep only the last result for each tool_call_id."""
    drop: set[int] = set()
    last_seen: dict[str | None, int] = {}
    in_run = False
    for i, message in enumerate(messages):
        if _opens_run(message):
            in_run = True
            last_seen = {}
        elif message.role is Role.TOOL and in_run:
            previous = last_seen.get(message.tool_call_id)
            if previous is not None:
                drop.add(previous)
            last_seen[message.tool_call_id] = i
        else:
            in_run = False
    kept = tuple(m for i, m in enumerate(messages) if i not in drop)
    return kept, len(drop)

def _strip_orphans(
    messages: tuple[Message, ...],
) -> tuple[tuple[Message, ...], tuple[str | None, ...]]:
    """Drop TOOL messages whose call isn't in the run directly before them."""
    kept: list[Message] = []
    stripped: list[str | None] = []
    run_ids: frozenset[str] = frozenset()
    for message in messages:
        if message.role is Role.TOOL:
            if message.tool_call_id in run_ids:
                kept.append(message)
            else:
                stripped.append(message.tool_call_id)
            continue
        # Any non-TOOL message ends the current run; an assistant message
        # with calls starts a new one (without calls, the set is empty).
        run_ids = frozenset(c.id for c in message.tool_calls)
        kept.append(message)
    return tuple(kept), tuple(stripped)

def _fill_dangling(messages: tuple[Message, ...]) -> tuple[tuple[Message, ...], int]:
    """Add an error result after each run for every call left unanswered."""
    out: list[Message] = []
    pending: tuple[ToolCall, ...] = ()
    answered: set[str | None] = set()
    for message in messages:
        if message.role is Role.TOOL:
            answered.add(message.tool_call_id)
        else:
            # The run (if any) ends here: close it before this message.
            out.extend(_placeholders(pending, answered))
            pending = message.tool_calls
            answered = set()
        out.append(message)
    out.extend(_placeholders(pending, answered))  # a run at the very end
    return tuple(out), len(out) - len(messages)

def repair_tool_history(messages: Sequence[Message]) -> RepairReport:
    """Return a history where every tool call has exactly one adjacent result.

    Pure and idempotent: it never changes its input, and repairing a
    repaired history changes nothing. The order of the passes matters:
    cleaning up first means the fill-in pass sees correct runs.
    """
    deduped, duplicates_removed = _dedup(tuple(messages))
    stripped, stripped_ids = _strip_orphans(deduped)
    filled, inserted = _fill_dangling(stripped)
    return RepairReport(
        messages=filled,
        inserted=inserted,
        duplicates_removed=duplicates_removed,
        stripped_ids=stripped_ids,
    )