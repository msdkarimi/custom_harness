from dataclasses import dataclass, field
from typing import Any, Literal

from langfuse import (
    Langfuse,
    LangfuseAgent,
    LangfuseGeneration,
    LangfuseTool,
    propagate_attributes,
)

from harness.core import (
    AssistantMessageCompleted,
    EngineFailed,
    Event,
    EventSink,
    HistoryCompacted,
    HistoryRewritten,
    LimitExceeded,
    Message,
    ModelCallStarted,
    ModelRequest,
    NoticeEmitted,
    StopReason,
    TextDelta,
    ToolCallEnded,
    ToolCallStarted,
    TurnEnded,
    Usage,
    UsageReported,
    UserMessageAdded,
)

type Level = Literal["DEFAULT", "WARNING", "ERROR"] # severity levels for observations

@dataclass
class _Turn:
    turn_id: str
    agent: LangfuseAgent
    generation: LangfuseGeneration | None = None
    first_token_seen: bool = False
    tools: dict[str, LangfuseTool] = field(default_factory=dict)
    error: str | None = None

class LangfuseSink:
    """The SDK exports in a background thread, so emit() never waits for the network."""

    def __init__(self, client: Langfuse, *, capture_content: bool = False, max_chars: int = 10_000) -> None:
        self._client = client
        self._capture = capture_content # whether to send actual message content
        self._max_chars = max_chars # truncation threshold for individual text values
        self._turns: dict[str, _Turn] = {}  # by session: a session runs one turn at a time

    async def emit(self, event: Event) -> None:
        turn = self._turns.get(event.session_id)

        # time to first token(TTFT), beneficial for:
        # - comparing model and provider responsiveness.
        # - measuring the impact of prompt length and prompt caching.
        if isinstance(event, TextDelta):
            if turn and turn.generation and not turn.first_token_seen:
                turn.first_token_seen = True
                turn.generation.update(completion_start_time=event.time_stamp)
            return

        with propagate_attributes(user_id=event.user_id or None, session_id=event.session_id, trace_name="turn"):
            if isinstance(event, UserMessageAdded):
                if turn is not None:  # earlier a caller closed the last turn without `TurnEnded` event received!
                    self._close(event.session_id, turn, "abandoned", "WARNING")
                self._turns[event.session_id] = _Turn(
                    turn_id=event.turn_id,
                    agent=self._client.start_observation(
                        name="turn",
                        as_type="agent",
                        input=self._text(event.message.content),
                        metadata={"turn_id": event.turn_id},
                    ),
                )
            elif turn is not None and turn.turn_id == event.turn_id:
                self._record(turn, event)

    def _record(self, turn: _Turn, event: Event) -> None:
        match event:
            case ModelCallStarted(request=request):
                turn.first_token_seen = False
                turn.generation = turn.agent.start_observation(
                    name="model-call",
                    as_type="generation",
                    model=request.model,
                    model_parameters={"max_tokens": request.max_tokens},
                    input=self._request(request),
                    metadata={"messages": len(request.messages), "tools": [t.name for t in request.tools]},
                )
            case UsageReported() if turn.generation:
                turn.generation.update(usage_details=_usage(event))
            case AssistantMessageCompleted(message=message):
                if turn.generation:
                    turn.generation.update(output=self._message(message)).end()
                    turn.generation = None
                if not message.tool_calls:
                    turn.agent.update(output=self._text(message.content))
            case ToolCallStarted(call=call):
                turn.tools[call.id] = turn.agent.start_observation(
                    name=call.name, as_type="tool", input=self._text(str(call.arguments)),
                )
            case ToolCallEnded(call=call, result=result):
                if tool := turn.tools.pop(call.id, None):
                    approval = result.approval
                    denied = approval is not None and not approval.allowed
                    level: Level = "WARNING" if denied else "ERROR" if result.is_error else "DEFAULT"
                    metadata: dict[str, object] = {"result_chars": len(result.content)}
                    if approval is not None:
                        # The tool's duration includes waited_ms. The reason is the user's text, so it stays out.
                        metadata["approval"] = approval.model_dump(mode="json", exclude={"reason"})
                    tool.update(
                        output=self._text(result.content),
                        metadata=metadata,
                        level=level,
                    ).end()
            case LimitExceeded(violation=violation):
                turn.agent.create_event(
                    name="limit", level="ERROR" if violation.severity == "stop" else "WARNING",
                    status_message=violation.message,
                )
            case NoticeEmitted(text=text):
                turn.agent.create_event(name="notice", level="WARNING", status_message=text)
            case HistoryCompacted(compaction=c):
                # The summary is a model call of its own, we record what it cost, never its text.
                turn.agent.start_observation(
                    name="compaction",
                    as_type="generation",
                    metadata={"removed": c.removed, "tokens_before": c.tokens_before, "duration_ms": c.duration_ms},
                ).update(usage_details=_usage_of(c.usage)).end()
            case HistoryRewritten():
                turn.agent.create_event(
                    name="history-rewritten",
                    metadata={"cleared": event.tool_results_cleared, "repaired": event.repaired_inserted},
                )
            case EngineFailed(error=error):
                turn.error = error
            case TurnEnded(stop_reason=reason):
                ok = reason is StopReason.END_TURN
                level = "ERROR" if reason is StopReason.ERROR else "DEFAULT" if ok else "WARNING"
                self._close(event.session_id, turn, turn.error or reason.value, level)

    def _close(self, session_id: str, turn: _Turn, status: str, level: Level) -> None:
        """End everything still open (a cancel or an error can leave a model call or tools running)."""
        for open_item in (turn.generation, *turn.tools.values(), turn.agent):
            if open_item is not None:
                open_item.update(level=level, status_message=status).end()
        self._turns.pop(session_id, None)

    # --- contents ---

    def _text(self, text: str) -> str | None:
        if not self._capture:
            return None
        if len(text) <= self._max_chars:
            return text
        return f"{text[:self._max_chars]}… [{len(text) - self._max_chars} more chars]"

    def _message(self, m: Message) -> dict[str, Any] | None:
        if not self._capture:
            return None
        out: dict[str, Any] = {"role": m.role.value, "content": self._text(m.content)}
        if m.tool_calls:
            out["tool_calls"] = [
                {"id": c.id, "name": c.name, "arguments": self._text(str(c.arguments))} for c in m.tool_calls
            ]
        return out

    def _request(self, request: ModelRequest) -> list[dict[str, Any] | None] | None:
        if not self._capture:
            return None
        system = [{"role": "system", "content": self._text(request.system_prompt)}] if request.system_prompt else []
        return [*system, *(self._message(m) for m in request.messages)]

def _usage_of(u: Usage) -> dict[str, int] | None:
    return _usage(UsageReported(
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cache_read_tokens=u.cache_read_tokens,
        cache_write_tokens=u.cache_write_tokens))

def _usage(u: UsageReported) -> dict[str, int] | None:
    if not (u.input_tokens or u.output_tokens):
        return None  # the provider reported nothing
    # Langfuse buckets must not overlap; our input_tokens includes the cached ones.
    details = {
        "input": u.input_tokens - u.cache_read_tokens - u.cache_write_tokens,
        "output": u.output_tokens,
    }
    if u.cache_read_tokens:
        details["input_cached_tokens"] = u.cache_read_tokens
    if u.cache_write_tokens:
        details["input_cache_write_tokens"] = u.cache_write_tokens
    return details


_check: type[EventSink] = LangfuseSink