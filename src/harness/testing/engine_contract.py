"""Contract every Engine must pass.

Usage:
    class TestMyEngineContract(EngineContract):
        @pytest.fixture
        def make_engine(self) -> EngineFactory:
            return lambda script: MyEngine(...)
"""


import pytest

from harness.core import (
    AssistantMessageCompleted,
    EngineFailed,
    Event,
    EventAdapter,
    StopReason,
    TextDelta,
    ToolCallEnded,
    ToolCallStarted,
    ToolResult,
    TurnEnded,
    TurnStarted,
)
from harness.engines.fake import FakeFailure, FakeText, FakeToolCall
from harness.testing.utils import (
    EngineFactory,
    collect_events,
    get_last_event,
    given_tool_call_must_fail,
    make_ctx,
    recording_given_tool_calls,
)


class EngineContract:

    @pytest.fixture
    def make_engine(self) -> EngineFactory:
        raise NotImplementedError("Provide a make_engine fixture in the subclass")

    async def test_envelope_has_one_start_and_one_finish(self, make_engine: EngineFactory) -> None:
        events = await collect_events(
            engine=make_engine(
                [
                    [
                        FakeText(text="hello")
                    ]
                ]
            ),
            ctx=make_ctx()
        )

        assert isinstance(events[0], TurnStarted)
        assert isinstance(events[-1], TurnEnded)
        assert sum(isinstance(e, TurnStarted) for e in events) == 1
        assert sum(isinstance(e, TurnEnded) for e in events) == 1

    async def test_events_are_stamped_in_order(self, make_engine: EngineFactory) -> None:
        events = await collect_events(engine=make_engine([[FakeText(text="hello")]]), ctx=make_ctx(turn_id="turn-42"))

        assert [e.seq for e in events] == list(range(len(events)))
        assert {e.turn_id for e in events} == {"turn-42"}

    async def test_text_deltas_add_up_to_the_message(self, make_engine: EngineFactory) -> None:
        text = "The quick brown fox jumps over the lazy dog"
        events = await collect_events(engine=make_engine([[FakeText(text=text)]]), ctx=make_ctx())

        streamed = "".join(e.text for e in events if isinstance(e, TextDelta))
        messages = [e.message for e in events if isinstance(e, AssistantMessageCompleted)]
        assert streamed == text, f"Streamed text: {streamed}, the original text: {text}"
        assert messages[-1].content == text
        assert get_last_event(events).stop_reason is StopReason.END_TURN

    async def test_tool_call_runs_the_given_tool(self, make_engine: EngineFactory) -> None:
        tool, calls = recording_given_tool_calls()
        script = [[FakeToolCall(name="echo", arguments={"value": "x"}), FakeText(text="done")]]
        events = await collect_events(engine=make_engine(script), ctx=make_ctx(tools=[tool]))

        started = [e for e in events if isinstance(e, ToolCallStarted)]
        done = [e for e in events if isinstance(e, ToolCallEnded)]
        assert calls == [{"value": "x"}]
        assert len(started) == len(done) == 1
        assert done[0].call.id == started[0].call.id
        assert done[0].result == ToolResult(content="echo:x")
        assert events.index(started[0]) < events.index(done[0])

    async def test_unknown_tool_is_an_error_result_not_a_crash(self, make_engine: EngineFactory) -> None:
        events = await collect_events(engine=make_engine([[FakeToolCall(name="missing")]]), ctx=make_ctx())

        done = [e for e in events if isinstance(e, ToolCallEnded)]
        assert done[0].result.is_error, "it should fail because tool named: `mising` is not in the list of tool specs."
        assert get_last_event(events).stop_reason is StopReason.END_TURN

    async def test_failing_tool_is_an_error_result(self, make_engine: EngineFactory) -> None:
        script = [[FakeToolCall(name="explode")]]
        events = await collect_events(engine=make_engine(script), ctx=make_ctx(tools=[given_tool_call_must_fail()]))

        done = [e for e in events if isinstance(e, ToolCallEnded)]
        assert done[0].result.is_error, "tool"
        assert "boom" in done[0].result.content

    async def test_engine_failure_becomes_events(self, make_engine: EngineFactory) -> None:
        events = await collect_events(engine=make_engine([[FakeFailure(message="model down")]]), ctx=make_ctx())

        failures = [e for e in events if isinstance(e, EngineFailed)]
        assert len(failures) == 1
        assert "model down" in failures[0].error
        assert get_last_event(events).stop_reason is StopReason.ERROR

    async def test_cancel_stops_after_the_current_event(self, make_engine: EngineFactory) -> None:
        engine = make_engine([[FakeText(text="a long answer that streams in many chunks")]])
        ctx = make_ctx()
        events: list[Event] = []
        async for event in engine.run_turn(ctx):
            events.append(event)
            if isinstance(event, TextDelta):
                ctx.cancel.set()

        assert sum(isinstance(e, TextDelta) for e in events) == 1
        assert get_last_event(events).stop_reason is StopReason.CANCELLED

    async def test_max_steps_is_enforced(self, make_engine: EngineFactory) -> None:
        script = [[FakeText(text="one"), FakeText(text="two"), FakeText(text="three")]]
        events = await collect_events(engine=make_engine(script), ctx=make_ctx(max_steps=2))

        messages = [e for e in events if isinstance(e, AssistantMessageCompleted)]
        assert len(messages) == 2 , f"len(messages) = {len(messages)} instead of 2."
        reason = get_last_event(events).stop_reason
        assert reason is StopReason.MAX_STEPS, f"Instead of `StopReason.MAX_STEPS` it got reason: {reason}"

    async def test_session_ids_turn_ids_are_correctly_shared_with_subsequent_turns(self, make_engine: EngineFactory) -> None:
        session_id = "session_x"
        script = [[FakeText(text="one"), FakeToolCall(name="echo", arguments={"value":"Hi there!"}), FakeText(text="three")]]
        ctx = make_ctx(session_id=session_id)

        events = await collect_events(engine=make_engine(script), ctx=ctx)

        all_assistant_calls = [e for e in events if isinstance(e, AssistantMessageCompleted)]
        all_started_tool_calls = [e for e in events if isinstance(e, ToolCallStarted)]
        all_ended_tool_calls = [e for e in events if isinstance(e, ToolCallEnded)]

        assert all_assistant_calls[-1].session_id == session_id , "session_ids should be the same across single turn for assistant calls."
        assert all_started_tool_calls[-1].session_id == session_id, "session_ids should be the same across single turn for started calls."
        assert all_ended_tool_calls[-1].session_id == session_id, "session_ids should be the same across single turn for ended calls."

    async def test_events_are_json_serializable(self, make_engine: EngineFactory) -> None:
        script = [[FakeText(text="one"), FakeText(text="two")]]
        events = await collect_events(engine=make_engine(script), ctx=make_ctx())

        for e in events:
            assert EventAdapter.validate_json(e.model_dump_json()) == e, f"Event: {e} is not JSON serializable!"
