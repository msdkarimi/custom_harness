from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from harness.core.compaction import Compaction
from harness.core.limits import LimitViolation
from harness.core.messages import Message, ToolCall
from harness.core.model import HarnessModel
from harness.core.provider import ModelRequest
from harness.core.tools import ToolResult


class StopReason(StrEnum):
    """Reason for stopping given event."""
    CANCELLED = "cancelled"
    ERROR = "error"
    MAX_STEPS = "max_steps"
    END_TURN = "end_turn"
    LIMIT = "limit"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"

class Event(HarnessModel):
    """Base class for events. properties will be stamped by engine, because it has right knowledge about the context under execution."""
    session_id: str = ""
    user_id: str = ""
    turn_id: str = ""
    seq: int = -1
    time_stamp: datetime =  Field(default_factory=lambda: datetime.now(UTC))

class TurnStarted(Event):
    """Turn started event."""
    kind: Literal["turn_started"] = "turn_started"

class TurnEnded(Event):
    """Turn ended event."""
    kind: Literal["turn_ended"] = "turn_ended"
    stop_reason: StopReason = StopReason.END_TURN

class EngineFailed(Event):
    """Engine failed event."""
    kind: Literal["engine_failed"] = "engine_failed"
    error: str

class ToolCallStarted(Event):
    """Tool call started event."""
    kind: Literal["tool_call_started"] = "tool_call_started"
    call: ToolCall

class ToolCallEnded(Event):
    """Tool call ended event."""
    kind: Literal["tool_call_ended"] = "tool_call_ended"
    call: ToolCall
    result: ToolResult

class AssistantMessageCompleted(Event):
    """Assistant message completed event."""
    kind: Literal["assistant_message_completed"] = "assistant_message_completed"
    message: Message


class TextDelta(Event):
    """Text delta event."""
    kind: Literal["text_delta"] = "text_delta"
    text: str

class LimitExceeded(Event):
    """Limit exceeded event."""
    kind: Literal["limit_exceeded"] = "limit_exceeded"
    violation: LimitViolation

class UsageReported(Event):
    """Usage reported event."""
    kind: Literal["usage_reported"] = "usage_reported"
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    model: str | None = None # for meter to control the $.



class UserMessageAdded(Event):
    """Session saved the user's message. Session-level event: seq stays -1."""
    kind: Literal["user_message_added"] = "user_message_added"
    message: Message

class HistoryRewritten(Event):
    """Session rewrote the stored model history (counts only, no content)."""
    kind: Literal["history_rewritten"] = "history_rewritten"
    repaired_inserted: int = Field(default=0, ge=0)
    duplicates_removed: int = Field(default=0, ge=0)
    orphans_stripped: int = Field(default=0, ge=0)
    tool_results_cleared: int = Field(default=0, ge=0)

class HistoryCompacted(Event):
    """The older messages were replaced by a summary. Session saves the shorter history.

    Carries the summary, so it is logged like a message and only sent to telemetry as counts.
    """
    kind: Literal["history_compacted"] = "history_compacted"
    compaction: Compaction

class NoticeEmitted(Event):
    """Something the user should see that is not part of the conversation.
    Like refusal
    """
    kind: Literal["notice"] = "notice"
    level: Literal["info", "warning"] = "info"
    text: str

class ContextEdited(Event):
    """The provider cleared context server-side before the model saw it. Logged, not stored.
    This is for providers like Anthropic, in which removes the old tool calls before calling the model.
    """
    kind: Literal["context_edited"] = "context_edited"
    edit: str
    cleared_tool_uses: int = Field(default=0, ge=0)
    cleared_input_tokens: int = Field(default=0, ge=0)

class ModelCallStarted(Event):
    """One model call begins. For telemetry only: carries the full request, so it is never logged."""
    kind: Literal["model_call_started"] = "model_call_started"
    request: ModelRequest

AnyEvent = Annotated[
    TurnStarted
    | TextDelta
    | AssistantMessageCompleted
    | ToolCallStarted
    | ToolCallEnded
    | EngineFailed
    | TurnEnded
    | LimitExceeded
    | UsageReported
    | UserMessageAdded
    | NoticeEmitted
    | HistoryRewritten
    | ContextEdited
    | ModelCallStarted
    | HistoryCompacted,
    Field(discriminator="kind")
]

EventAdapter: TypeAdapter[AnyEvent] = TypeAdapter(AnyEvent)




