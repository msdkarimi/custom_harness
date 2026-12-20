import asyncio
import io

from harness.clients.cli import QUIT_HINT, ReadLine, Repl
from harness.core import Message
from harness.engines import EchoEngine, FakeEngine, FakeFailure, FakeText
from harness.runtime import Session
from harness.sessions import InMemoryConversationStore, NullEventSink


def lines(*items: str) -> ReadLine:
    """A read_line that returns ``items`` one by one, then None (EOF)."""
    remaining = iter(items)

    async def read_line() -> str | None:
        return next(remaining, None)

    return read_line


def make_session(
    engine: EchoEngine | FakeEngine,
    *,
    store: InMemoryConversationStore | None = None,
    max_input_chars: int | None = None,
) -> Session:
    return Session(
        "s1",
        user_id="user_1",
        engine=engine,
        store=store if store is not None else InMemoryConversationStore(),
        sink=NullEventSink(),
        max_input_chars=max_input_chars,
    )


async def run(session: Session, *inputs: str) -> str:
    out = io.StringIO()
    await Repl(session, read_line=lines(*inputs), out=out).run()
    return out.getvalue()


class FailingFirstAppendStore(InMemoryConversationStore):
    def __init__(self) -> None:
        super().__init__()
        self.fail_next = True

    async def append(self, session_id: str, message: Message) -> None:
        if self.fail_next:
            self.fail_next = False
            raise OSError("disk full")
        await super().append(session_id, message)


async def test_reply_is_printed() -> None:
    output = await run(make_session(EchoEngine()), "hi")

    assert output == "echo: hi\n"


async def test_blank_lines_are_skipped() -> None:
    engine = FakeEngine([[FakeText(text="one")]])

    output = await run(make_session(engine), "", "   ", "hi")

    assert len(engine.received_turn_ctx) == 1
    assert output == "one\n"


async def test_exit_command_stops_reading() -> None:
    engine = FakeEngine([[FakeText(text="one")]])  # a second turn would fail with ScriptExhausted

    output = await run(make_session(engine), "hi", "/exit", "never read")

    assert len(engine.received_turn_ctx) == 1
    assert "[error" not in output
    assert output == "one\n"


async def test_store_failure_is_reported_and_repl_continues() -> None:
    session = make_session(EchoEngine(), store=FailingFirstAppendStore())

    output = await run(session, "first", "second")

    assert "[failed: disk full]" in output
    assert "echo: second" in output


async def test_too_long_input_is_reported_and_repl_continues() -> None:
    session = make_session(EchoEngine(), max_input_chars=5)

    output = await run(session, "x" * 6, "ok")

    assert "[failed:" in output
    assert "echo: ok" in output


async def test_engine_failure_is_shown() -> None:
    output = await run(make_session(FakeEngine([[FakeFailure(message="model down")]])), "hi")

    assert "[❌error: FakeEngineFailure: model down]" in output


async def test_interrupt_during_turn_cancels_it() -> None:
    session = make_session(EchoEngine(delay=0.01, chunk_size=1))  # slow enough to interrupt
    out = io.StringIO()
    repl = Repl(session, read_line=lines("hello world"), out=out)

    task = asyncio.create_task(repl.run())

    async def wait_for_streaming() -> None:
        while "echo" not in out.getvalue():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(wait_for_streaming(), timeout=1) # wait intentionally to simulate cancellation in middle of generation
    repl.on_interrupt()  # send SIGINT interrupt
    await asyncio.wait_for(task, timeout=1)

    output = out.getvalue()
    assert "[cancelled]" in output
    assert "echo: hello world" not in output  # the reply was cut off


async def test_interrupt_when_idle_shows_hint() -> None:
    out = io.StringIO()
    repl = Repl(make_session(EchoEngine()), read_line=lines(), out=out)

    repl.on_interrupt()

    assert QUIT_HINT in out.getvalue()