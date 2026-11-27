import pytest
from pydantic import ValidationError

from harness.core import EngineFailed, Message, Role, StopReason
from harness.engines import FakeEngine, FakeText
from harness.testing import collect_events, get_last_event, make_ctx


async def test_each_turn_consumes_one_scripted_turn() -> None:
    engine = FakeEngine(turns=[[FakeText(text="first")], [FakeText(text="second")]])

    await collect_events(engine=engine, ctx=make_ctx(turn_id="t1"))
    assert engine.remaining_turns == 1
    await collect_events(engine=engine, ctx=make_ctx(turn_id="t2"))
    assert engine.remaining_turns == 0

async def test_exhausted_script_fails_given_turn()-> None:
    engine = FakeEngine(turns=[])

    events = await collect_events(engine=engine, ctx=make_ctx(turn_id="t1"))

    assert any(isinstance(e, EngineFailed) and "ScriptExhausted" in e.error for e in events)
    assert get_last_event(events=events).stop_reason == StopReason.ERROR


async def test_records_context_it_receives()-> None:
    engine = FakeEngine(turns=[[FakeText(text="first")], [FakeText(text="second")]])
    ctx = make_ctx(turn_id="t1")
    await collect_events(engine=engine, ctx=ctx)

    assert engine.received_turn_ctx == [ctx], "mismatch between received turn ctx and the passed one!"

def test_invalid_chunksize_is_rejected()-> None:
    with pytest.raises(ValueError):
        FakeEngine(turns=[[FakeText(text="first")]], chunk_size=0)


def test_only_tool_messages_can_be_errors() -> None:
    with pytest.raises(ValidationError):
        Message(role=Role.USER, content="x", is_error=True)

