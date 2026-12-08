from collections.abc import Callable, Iterable, Mapping, Sequence

from harness.core import (
    Engine,
    Event,
    HarnessModel,
    Message,
    Role,
    ToolCallContext,
    ToolResult,
    ToolSpec,
    TurnContext,
    TurnEnded,
)
from harness.runtime import Session

type Script = Sequence[Sequence[HarnessModel]]
type EngineFactory = Callable[[Script], Engine]

def make_ctx(
        *,
        tools: Iterable[ToolSpec] = (),
        max_steps: int = 50,
        turn_id: str = "turn_1",
        session_id: str = "session_1",
) -> TurnContext:
    return TurnContext(
        user_id="user_1",
        tools=tuple(tools),
        max_steps=max_steps,
        turn_id=turn_id,
        session_id=session_id,
        messages=(Message(role=Role.USER, content="hi"),),
    )

async def collect_events(
        *,
        engine: Engine,
        ctx: TurnContext,
)->list[Event]:
    return [e async for e in engine.run_turn(ctx)]

async def collect_events_via_session(session:Session, user_message:str= "hi")->list[Event]:
    return [m async for m in session.submit(user_message)]



def get_last_event(events: Sequence[Event]) -> TurnEnded:
    last_event = events[-1]
    assert isinstance(last_event, TurnEnded)
    return last_event

def recording_given_tool_calls(
        name:str = "echo"
)-> tuple[ToolSpec, list[Mapping[str, object]]]:

    calls: list[Mapping[str, object]] = []

    async def handler(args: Mapping[str, object], tc_ctx:ToolCallContext) -> ToolResult:
        calls.append(args)
        return ToolResult(content=f"echo:{args.get('value')}")

    spec = ToolSpec(
        name=name,
        description="Echo the value back.",
        input_schema={"type": "object", "properties": {"value": {"type": "string"}}},
        handler=handler,
        read_only=True,
    )
    return spec, calls

def given_tool_call_must_fail(
        name:str = "explode"
)->ToolSpec:

    async def _handler(args: Mapping[str, object], tc_ctx:ToolCallContext) -> ToolResult:
        raise RuntimeError("boom")

    return ToolSpec(name=name, description="Always fails.", input_schema={}, handler=_handler)
