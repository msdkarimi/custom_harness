from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from contextlib import aclosing
from datetime import UTC, datetime
from itertools import count
from typing import final

from harness.core import (
    EngineFailed,
    Event,
    HarnessError,
    StopReason,
    TurnContext,
    TurnEnded,
    TurnStarted,
)


class EngineContractViolation(HarnessError):
    """An engine subclass broke the event rules."""

class BaseEngine(ABC):
    """Optional base for engines. Guarantees the event envelope; subclasses implement `_run`.

        Guarantees for every turn:
          - exactly one TurnStarted first and one TurnEnded last
          - every event stamped with ctx.turn_id and a seq of 0, 1, 2, ...
          - exceptions become EngineFailed + TurnEnded(ERROR), never escape
          - ctx.cancel is honored after every event
        """

    name: str = "base"

    @final
    async def run_turn(self, ctx:TurnContext) -> AsyncGenerator[Event]:
        seq = count()

        def stamp[E:Event](given_event:E)->E:
            return given_event.model_copy(
                update={
                    "session_id":ctx.session_id,
                    "user_id":ctx.user_id,
                    "turn_id":ctx.turn_id,
                    "seq": next(seq),
                    "time_stamp": datetime.now(UTC),
                })

        yield stamp(TurnStarted())
        if ctx.cancel.is_set():
            yield stamp(TurnEnded(stop_reason=StopReason.CANCELLED))
            return

        stop = StopReason.END_TURN
        try:
            async with aclosing(self._run(ctx)) as events:
                async for event in events:
                    if isinstance(event, TurnEnded):
                        stop = event.stop_reason
                        break
                    if isinstance(event, TurnStarted):
                        raise EngineContractViolation("Engines must not emit TurnStarted, it violates contracts!")
                    yield stamp(event)
                    if ctx.cancel.is_set():
                        stop = StopReason.CANCELLED
                        break
        except Exception as exc: # noqa R
            yield stamp(EngineFailed(error=f"{type(exc).__name__}: {exc!s}"))
            stop = StopReason.ERROR
        yield stamp(TurnEnded(stop_reason=stop))


    @abstractmethod
    def _run(self, ctx:TurnContext) -> AsyncGenerator[Event]:
        """Yields the events of one turn.
    
        Do not emit TurnStarted. To end with a non-default stop reason, yield
        TurnFinished(stop_reason=...) as the last event.
        """
