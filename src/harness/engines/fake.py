import asyncio
from collections import deque
from collections.abc import AsyncGenerator, Iterable, Sequence
from uuid import uuid4

from pydantic import Field, JsonValue

from harness.core import (
    AssistantMessageCompleted,
    Event,
    HarnessError,
    HarnessModel,
    Message,
    Role,
    StopReason,
    TextDelta,
    ToolCall,
    ToolCallEnded,
    ToolCallStarted,
    TurnContext,
    TurnEnded,
    invoke_tool,
)
from harness.engines.base import BaseEngine
from harness.engines.utils import chunk_text


class FakeEngineFailure(HarnessError):
    pass
class ScriptExhausted(HarnessError):
    pass



class FakeText(HarnessModel):
    text: str
class FakeToolCall(HarnessModel):
    name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    call_id: str | None = None
class FakeToolCalls(HarnessModel):
    calls: tuple[FakeToolCall]
    call_id: str | None = None

class FakeFailure(HarnessModel):
    message: str = "This is a fake failure"



type FakeStep = FakeText | FakeToolCall | FakeFailure | FakeToolCalls

class FakeEngine(BaseEngine):
    """Scripted engin for offline tests"""
    name= "fake"




    def __init__(self,
                 turns: Iterable[Sequence[HarnessModel]],
                 *,
                 chunk_size:int = 8,
                 step_delay:float = 0.0,
                 )->None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self._turns: deque[tuple[HarnessModel, ...]] = deque(tuple(t) for t in turns)
        self._chunk_size = chunk_size
        self._step_delay = step_delay # to simulate the model's latency for token generation.
        self.received_turn_ctx: list[TurnContext] = []

    @property
    def remaining_turns(self) -> int:
        return len(self._turns)

    @property
    def get_received_turn_ctx(self) -> list[TurnContext]:
        return self.received_turn_ctx

    @staticmethod
    def _make_call(step: FakeToolCall) -> ToolCall:
        return ToolCall(id=step.call_id or f"call_{uuid4().hex[:8]}", name=step.name, arguments=step.arguments)

    async def _run(self, ctx:TurnContext) -> AsyncGenerator[Event]:
        self.received_turn_ctx.append(ctx)
        if not self._turns:
            raise ScriptExhausted("No turns left, script is exhausted!")

        steps = self._turns.popleft()

        for index, step in enumerate(steps):
            if index+1 > ctx.max_steps:
                yield TurnEnded(stop_reason=StopReason.MAX_STEPS)
                return
            if self._step_delay > 0:
                await asyncio.sleep(self._step_delay)

            match step:
                case FakeText(text=text):
                    for chunk in chunk_text(text, self._chunk_size):
                        yield TextDelta(text=chunk)
                    yield AssistantMessageCompleted(message=Message(role=Role.ASSISTANT, content=text))

                case FakeToolCall():
                    if step.name != "tool_with_missing_result":
                        call = ToolCall(name=step.name, arguments=step.arguments, id=step.call_id or f"call_{uuid4().hex[:8]}")
                        yield AssistantMessageCompleted(message=Message(role=Role.ASSISTANT, tool_calls=(call,)))
                        yield ToolCallStarted(call=call)
                        result = await invoke_tool(ctx.tools, call, session_id=ctx.session_id, turn_id=ctx.turn_id)
                        yield ToolCallEnded(call=call, result=result)
                    else:
                        call = ToolCall(name=step.name, arguments=step.arguments,
                                        id=step.call_id or f"call_{uuid4().hex[:8]}")
                        yield AssistantMessageCompleted(message=Message(role=Role.ASSISTANT, tool_calls=(call,)))
                        yield ToolCallStarted(call=call)
                case FakeToolCalls(calls=steps):
                    calls = tuple(self._make_call(s) for s in steps)
                    yield AssistantMessageCompleted(message=Message(role=Role.ASSISTANT, tool_calls=calls))
                    for call in calls:
                        yield ToolCallStarted(call=call)
                        result = await invoke_tool(ctx.tools, call, session_id=ctx.session_id, turn_id=ctx.turn_id)
                        yield ToolCallEnded(call=call, result=result)

                case FakeFailure(message=message):
                    raise FakeEngineFailure(message)
