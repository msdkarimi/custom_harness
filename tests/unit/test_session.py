import asyncio
import logging
from collections.abc import Callable, Sequence
from contextlib import aclosing

import pytest

from harness.core import (
    ConversationStore,
    EngineFailed,
    Event,
    EventSink,
    MaxInputCharsError,
    Message,
    Role,
    StopReason,
    TextDelta,
    ToolCall,
    ToolSpec,
    UserMessageAdded,
)
from harness.engines import FakeEngine, FakeFailure, FakeText, FakeToolCall
from harness.runtime.repair import INTERRUPTED_TOOL_RESULT
from harness.runtime.session import Session
from harness.sessions import InMemoryConversationStore, NullEventSink
from harness.testing import (
    ListEventSink,
    collect_events_via_session,
    get_last_event,
    given_tool_call_must_fail,
    recording_given_tool_calls,
)

logger = logging.getLogger(__name__)

def make_session(
    engine: FakeEngine,
    *,
    session_id: str = "s1",
    store: ConversationStore | None = None,
    sink: EventSink | None = None,
    tools: tuple[ToolSpec, ...] = (),
) -> Session:
    return Session(
        session_id,
        user_id="user_1",
        engine=engine,
        store=store if store is not None else InMemoryConversationStore(),
        sink=sink if sink is not None else NullEventSink(),
        tools=tools,
    )

def message(role:Role=Role.USER,  content:str="hello", tool_calls:tuple[ToolCall,...]=(), tool_call_id:str|None=None, is_error:bool=False) -> Message:
    match role:
        case Role.ASSISTANT:
            return Message(role=Role.ASSISTANT, content=content, tool_calls=tool_calls, tool_call_id= tool_call_id)
        case Role.SYSTEM:
            return Message(role=Role.SYSTEM, content=content, tool_calls=tool_calls, tool_call_id= tool_call_id)
        case Role.TOOL:
            return Message(role=Role.TOOL, content=content, tool_call_id= tool_call_id, is_error=is_error)
        case _:
            return Message(role=Role.USER, content=content, tool_calls=tool_calls, tool_call_id= tool_call_id)

class CancelDuringLoadStore(InMemoryConversationStore):
    def __init__(self) -> None:
        super().__init__()
        self.on_load: Callable[[], None] = lambda: None

    async def load(self, session_id: str) -> tuple[Message, ...]:
        self.on_load()
        return await super().load(session_id)

class FailingFirstAppendStore(InMemoryConversationStore):
    """The first append raises, like a full disk; later appends work."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_next = True

    async def append(self, session_id: str, message: Message) -> None:
        if self.fail_next:
            self.fail_next = False
            raise OSError("disk full")
        await super().append(session_id, message)

class BrokenSink:
    async def emit(self, event: Event) -> None:
        raise RuntimeError("telemetry down")


class CountingReplaceStore(InMemoryConversationStore):
    """Counts replace() calls, to check when Session rewrites the history."""

    def __init__(self) -> None:
        super().__init__()
        self.replace_calls = 0

    async def replace(self, session_id: str, messages: Sequence[Message]) -> None:
        self.replace_calls += 1
        await super().replace(session_id, messages)

# ---------- saving the conversation ----------

async def test_user_message_saved_before_engine_runs() -> None:
    engine = FakeEngine([[FakeText(text="hello")]])
    session = make_session(engine)  # plain InMemoryConversationStore, no cancel

    await collect_events_via_session(session, user_message="hi there!")

    # The engine's input already ended with the user's message, so it was saved and loaded before the engine ran.
    assert engine.received_turn_ctx[0].messages == (message(content="hi there!"),)


async def test_assistant_reply_saved() -> None:
    generation = "hello, how can you help you?"
    store = InMemoryConversationStore()
    engine = FakeEngine([[FakeText(text=generation)]])
    session = make_session(engine, session_id="s1", store=store)
    await collect_events_via_session(session, "Hi there!")

    events = await store.load(session_id="s1")

    assert tuple(events[1]) == tuple(Message(role=Role.ASSISTANT, content=generation))


async def test_tool_call_and_result_saved_in_order() -> None:
    echo, _ = recording_given_tool_calls()
    store = InMemoryConversationStore()
    engine = FakeEngine([[
        FakeToolCall(name="echo", arguments={"value": "x"}, call_id="c1"),
        FakeText(text="task is done."),
    ]])

    session = make_session(engine, session_id="s1", store=store, tools=(echo,))

    await collect_events_via_session(session, "use echo tool")

    call = ToolCall(id="c1",name="echo", arguments={"value": "x"})

    assert await store.load(session_id="s1") == (
        message(content="use echo tool"),
        message(role=Role.ASSISTANT, content="", tool_calls=(call,)),
        message(role=Role.TOOL, content="echo:x", tool_call_id=call.id, tool_calls=(call,)),
        message(role=Role.ASSISTANT, content="task is done."),
    )


@pytest.mark.parametrize(
    ("tools", "name", "expected_error"),
    [
        ((), "missing", True),
        ((given_tool_call_must_fail(),), "explode", True),
        ((recording_given_tool_calls()[0],), "echo", False),
    ],
    ids=["unknown_tool", "tool_raises", "tool_succeeds"],
)
async def test_tool_message_keeps_is_error_field(
    tools: tuple[ToolSpec, ...], name: str, expected_error: bool
) -> None:
    store = InMemoryConversationStore()
    session = make_session(
        FakeEngine([[FakeToolCall(name=name, call_id="c1")]]), session_id="s1", store=store, tools=tools
    )

    await collect_events_via_session(session, "go")

    tool_messages = [m for m in await store.load("s1") if m.role is Role.TOOL]
    assert len(tool_messages) == 1
    assert tool_messages[0].is_error is expected_error


# ---------- history across turns ----------

async def test_second_turn_sees_first_turn() -> None:
    store = InMemoryConversationStore()
    engine = FakeEngine([
        [FakeText(text="hello there!")], # turn 1
        [FakeText(text="have a good day! Bye.")] # turn 2
    ])


    session = make_session(engine, session_id="s1", store=store)

    await collect_events_via_session(session, "Hey GPT!")
    await collect_events_via_session(session, "Bye!")


    messages = await store.load("s1")

    assert len(messages) == 4
    assert engine.get_received_turn_ctx[1].messages == (
        message(content="Hey GPT!"),
        message(role=Role.ASSISTANT, content="hello there!"),
        message(content="Bye!")
    )

async def test_new_session_on_same_store_resumes_history() -> None:
    store = InMemoryConversationStore()
    await collect_events_via_session(make_session(FakeEngine([[FakeText(text="first")]]), store=store), "one")

    engine = FakeEngine([[FakeText(text="second")]])
    resumed = make_session(engine, store=store)  # e.g. after a process restart
    await collect_events_via_session(resumed, "two")

    assert engine.received_turn_ctx[0].messages == (message(content="one"), message(role=Role.ASSISTANT, content="first"), message(content="two"))


async def test_turn_ids_come_from_factory() -> None:
    session = Session(
        "s1",
        user_id="user_1",
        engine=FakeEngine([[FakeText(text="a")], [FakeText(text="b")]]),
        store=InMemoryConversationStore(),
        sink=NullEventSink(),
        new_turn_id=iter(["t1", "t2"]).__next__,
    )

    first = await collect_events_via_session(session, "one")
    second = await collect_events_via_session(session, "two")

    assert {e.turn_id for e in first} == {"t1"}
    assert {e.turn_id for e in second} == {"t2"}


# ---------- events and telemetry ----------

async def test_caller_and_sink_see_same_events() -> None:
    sink = ListEventSink()
    session = make_session(FakeEngine([[FakeText(text="hello")]]), sink=sink)

    events = await collect_events_via_session(session, "hi")

    assert isinstance(sink.events[0], UserMessageAdded)
    assert sink.events[1:] == events


async def test_broken_sink_does_not_break_turn(caplog: pytest.LogCaptureFixture) -> None:
    store = InMemoryConversationStore()
    session = make_session(FakeEngine([[FakeText(text="hello there!")]]), store=store, sink=BrokenSink())

    with caplog.at_level(logging.WARNING, logger="harness.runtime.session"):
        events = await collect_events_via_session(session, "hi")

    assert get_last_event(events).stop_reason is StopReason.END_TURN
    assert await store.load("s1") == (message(content="hi"), message(role=Role.ASSISTANT, content="hello there!"))
    assert "Event sink failed" in caplog.text



# ---------- one turn at a time ----------

async def test_concurrent_submits_do_not_overlap() -> None:
    store = InMemoryConversationStore()
    engine = FakeEngine([[FakeText(text="hello from gpt")], [FakeText(text="goodbye")]], step_delay=0.1)
    session = make_session(engine, session_id="s1", store=store)


    await asyncio.gather(
        collect_events_via_session(session, "hi"),
        collect_events_via_session(session, "bye!"),
    )

    assert await store.load("s1") == (
        message(content="hi"),
        message(role=Role.ASSISTANT, content="hello from gpt"),
        message(content="bye!"),
        message(role=Role.ASSISTANT, content="goodbye"),
    )

    assert engine.get_received_turn_ctx[1].messages == (
        message(content="hi"),
        message(role=Role.ASSISTANT, content="hello from gpt"),
        message(content="bye!"),
    )


async def test_abandoned_stream_holds_lock_until_closed() -> None:
    engine = FakeEngine([[FakeText(text="hello")], [FakeText(text="bye dear user!")]])
    store = InMemoryConversationStore()
    session = make_session(engine, session_id="s1", store=store)
    stream = session.submit("Hi gpt!")
    async for _ in stream:
        break


    assert session.if_session_lock_is_acquired()
    await stream.aclose()
    assert not session.if_session_lock_is_acquired()


async def test_aclosing_releases_lock_for_next_turn() -> None:
    session = make_session(FakeEngine([[FakeText(text="first")], [FakeText(text="second")]]))

    async with aclosing(session.submit("one")) as stream:
        async for _ in stream:
            break

    events = await asyncio.wait_for(collect_events_via_session(session, "two"), timeout=0.005)  # a deadlock becomes a failure

    assert get_last_event(events).stop_reason is StopReason.END_TURN


# ----------------- Cancel ---------------------


async def test_cancel_stops_running_turn() -> None:
    store = InMemoryConversationStore()
    session = make_session(
        FakeEngine([[FakeText(text="a very long reply that streams in chunks")]]), store=store
    )

    events: list[Event] = []
    async with aclosing(session.submit("hi")) as stream:
        async for event in stream:
            events.append(event)
            if isinstance(event, TextDelta):
                session.cancel()

    assert get_last_event(events).stop_reason is StopReason.CANCELLED
    # cancelled before AssistantMessageCompleted, so only the user message is saved
    assert await store.load("s1") == (message(content="hi"),)


async def test_cancel_when_idle_does_not_affect_next_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = make_session(FakeEngine([[FakeText(text="hello")]]), session_id="tst_session_id")

    with caplog.at_level(logging.DEBUG, logger="harness.runtime.session"):
        session.cancel()  # nothing running: must be a no-op

    events = await collect_events_via_session(session, "hi")

    assert "Cancelling Idle session tst_session_id has no effect!" in caplog.text
    assert get_last_event(events).stop_reason is StopReason.END_TURN


async def test_cancel_during_setup_is_not_lost() -> None:
    store = CancelDuringLoadStore()
    session = make_session(FakeEngine([[FakeText(text="hello")]]), store=store)
    store.on_load = session.cancel

    events = await collect_events_via_session(session, "hi")

    assert get_last_event(events).stop_reason is StopReason.CANCELLED
    assert await store.load("s1") == (message(content="hi"),)


# ---------- failures ----------

async def test_store_failure_raises_and_leaves_session_usable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # this is just for testing, in real cases the store crash should not be caught
    store = FailingFirstAppendStore()
    session = make_session(FakeEngine([[FakeText(text="hello")]]), store=store)

    with pytest.raises(OSError, match="disk full"):
        await collect_events_via_session(session, "hi")

    with caplog.at_level(logging.DEBUG, logger="harness.runtime.session"):
        session.cancel()
    assert "Cancelling Idle session" in caplog.text  # finally ran: no stale cancel flag left behind

    events = await collect_events_via_session(session, "again")  # lock released, session still works
    assert get_last_event(events).stop_reason is StopReason.END_TURN


async def test_engine_failure_ends_turn_with_error() -> None:
    store = InMemoryConversationStore()
    session = make_session(FakeEngine([[FakeFailure()]]), store=store)

    events = await collect_events_via_session(session, "hi")

    assert any(isinstance(e, EngineFailed) for e in events)
    assert get_last_event(events).stop_reason is StopReason.ERROR
    assert await store.load("s1") == (message(content="hi"),)


async def test_input_at_limit_is_accepted() -> None:
    session = Session(
        "s1",
        user_id="user_1",
        engine=FakeEngine([[FakeText(text="ok")]]),
        store=InMemoryConversationStore(),
        sink=NullEventSink(),
        max_input_chars=5,
    )

    events = await collect_events_via_session(session, "x" * 5)  # exactly at the limit

    assert get_last_event(events).stop_reason is StopReason.END_TURN


async def test_input_over_limit_is_rejected_and_not_saved() -> None:
    store = InMemoryConversationStore()
    session = Session(
        "s1",
        user_id="user_1",
        engine=FakeEngine([]),
        store=store,
        sink=NullEventSink(),
        max_input_chars=5,
    )

    with pytest.raises(MaxInputCharsError):
        await collect_events_via_session(session, "x" * 6)  # one over

    assert await store.load("s1") == ()  # nothing saved, so the session stays usable


def test_max_input_chars_must_be_positive() -> None:
    with pytest.raises(ValueError):
        Session(
            "s1",
            user_id="user_1",
            engine=FakeEngine([]),
            store=InMemoryConversationStore(),
            sink=NullEventSink(),
            max_input_chars=0,
        )

#----------- dangling tool calls are manages before session gets start its turn -------------

async def test_missing_tool_call_result_is_handled_by_repair() -> None:
    call = ToolCall(id="1a2b3c", name="tool_with_missing_result")
    spec, _ = recording_given_tool_calls("tool_with_missing_result")
    store = InMemoryConversationStore()
    engine = FakeEngine([[FakeToolCall(name="tool_with_missing_result", call_id="1a2b3c")]])
    session = Session(
        "s1",
        user_id="user_1",
        engine=engine,
        store=store,
        sink=NullEventSink(),
        tools=(spec,),
    )

    await collect_events_via_session(session, "hi")  # exactly at the limit
    await collect_events_via_session(session, "hi")  # exactly at the limit

    # messages = await store.load("s1")

    # assert engine.received_turn_ctx[1].messages == messages

    assert engine.received_turn_ctx[1].messages == (
        message(content="hi"),
        message(role=Role.ASSISTANT, content="", tool_calls=(call,)),
        Message(
            role=Role.TOOL,
            content=INTERRUPTED_TOOL_RESULT.format(name="tool_with_missing_result"),
            tool_call_id="1a2b3c",
            is_error=True,
        ),
        message(content="hi")
    )

async def test_clean_history_is_never_rewritten() -> None:
    echo, _ = recording_given_tool_calls()
    store = CountingReplaceStore()
    engine = FakeEngine([
        [FakeToolCall(name="echo", arguments={"value": "x"}, call_id="c1"), FakeText(text="done")],
        [FakeText(text="second reply")],
    ])
    session = make_session(engine, store=store, tools=(echo,))

    await collect_events_via_session(session, "use echo")  # turn 1: a call and its result, valid
    await collect_events_via_session(session, "again")     # turn 2: repair runs on a valid history

    assert store.replace_calls == 0


async def test_dangling_history_is_rewritten_once() -> None:
    store = CountingReplaceStore()
    call = ToolCall(id="c1", name="echo")
    await store.append("s1", message(content="use echo"))
    await store.append("s1", message(role=Role.ASSISTANT, content="", tool_calls=(call,)))  # no result: Ctrl-C

    engine = FakeEngine([[FakeText(text="first")], [FakeText(text="second")]])
    session = make_session(engine, store=store)

    await collect_events_via_session(session, "hi")     # repairs and saves
    await collect_events_via_session(session, "again")  # already clean now

    assert store.replace_calls == 1