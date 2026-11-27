import asyncio
from collections.abc import AsyncGenerator, Sequence

from harness.core import (
    HarnessError,
    ModelProvider,
    ModelRequest,
    ProviderEvent,
    ProviderFinished,
    ProviderStopReason,
    TextChunk,
    ToolCall,
    ToolCallReady,
    Usage,
)


class ProviderScriptExhausted(HarnessError):
    """The engine asked for more model responses than the script has."""


class ScriptedProvider:
    """Plays back one scripted response per stream() call and records every request."""

    def __init__(self, steps: Sequence[Sequence[ProviderEvent]], *, chunk_delay: float = 0.0) -> None:
        for i, step in enumerate(steps):
            finished = [e for e in step if isinstance(e, ProviderFinished)]
            if len(finished) != 1 or not isinstance(step[-1], ProviderFinished):
                raise ValueError(f"step {i} must end with exactly one ProviderFinished")
        self._steps = [tuple(step) for step in steps]
        self._chunk_delay = chunk_delay
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ProviderEvent]:
        index = len(self.requests)
        self.requests.append(request)
        if index >= len(self._steps):
            raise ProviderScriptExhausted(f"no scripted response for call {index + 1}")
        for event in self._steps[index]:
            if self._chunk_delay:
                await asyncio.sleep(self._chunk_delay)
            yield event


def text_step(text: str, *, usage: Usage | None = None) -> tuple[ProviderEvent, ...]:
    """A model response that only replies with text."""
    return (
        TextChunk(text=text),
        ProviderFinished(stop_reason=ProviderStopReason.END_TURN, usage=usage or Usage()),
    )


def tool_step(*calls: ToolCall | ToolCallReady, text: str = "") -> tuple[ProviderEvent, ...]:
    """A model response that calls tools (optionally with some text first).

    Pass a ToolCallReady (e.g. from ``tool_call_ready(id, name, "{bad")``) to script invalid arguments.
    """
    events: list[ProviderEvent] = [TextChunk(text=text)] if text else []
    events += [c if isinstance(c, ToolCallReady) else ToolCallReady(call=c) for c in calls]
    events.append(ProviderFinished(stop_reason=ProviderStopReason.TOOL_USE))
    return tuple(events)


_check: ModelProvider = ScriptedProvider([])