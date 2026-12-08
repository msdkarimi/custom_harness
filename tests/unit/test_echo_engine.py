import pytest

from harness.core import AssistantMessageCompleted, StopReason, TextDelta, TurnContext
from harness.engines import EchoEngine
from harness.engines.echo import NOTHING_TO_ECHO
from harness.testing import collect_events, get_last_event, make_ctx


async def test_echoes_last_message() -> None:
    events = await collect_events(engine=EchoEngine(), ctx=make_ctx())  # make_ctx sends "hi"

    deltas = "".join(e.text for e in events if isinstance(e, TextDelta))
    completed = [e for e in events if isinstance(e, AssistantMessageCompleted)]

    assert deltas == "echo: hi"
    assert len(completed) == 1
    assert completed[0].message.content == "echo: hi"
    assert get_last_event(events).stop_reason is StopReason.END_TURN


async def test_empty_history_does_not_crash() -> None:
    ctx = TurnContext(session_id="s1", user_id="user_1", turn_id="t1")  # no messages

    events = await collect_events(engine=EchoEngine(), ctx=ctx)

    completed = [e for e in events if isinstance(e, AssistantMessageCompleted)]
    assert completed[0].message.content == NOTHING_TO_ECHO
    assert get_last_event(events).stop_reason is StopReason.END_TURN


@pytest.mark.parametrize(
    "kwargs",
    [{"delay": -1.0}, {"chunk_size": 0}],
    ids=["negative_delay", "zero_chunk_size"],
)
def test_invalid_arguments_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        EchoEngine(**kwargs)  # type: ignore[arg-type]