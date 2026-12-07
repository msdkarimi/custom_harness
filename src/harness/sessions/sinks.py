import logging

from harness.core import Event, EventSink

logger = logging.getLogger(__name__)


class NullEventSink:
    """Discard every event, could be used when no telemetry is needed"""

    async def emit(self, event: Event) -> None:
        return


class FanOutSink:
    """Sends each event to every sink; one failing sink never blocks the others."""

    def __init__(self, *sinks: EventSink) -> None:
        self._sinks = sinks

    async def emit(self, event: Event) -> None:
        for sink in self._sinks:
            try:
                await sink.emit(event)
            except Exception:
                logger.warning("Sink %s failed for %s", type(sink).__name__,
                               type(event).__name__, exc_info=True)


_check:EventSink = NullEventSink()
_check_2:EventSink = FanOutSink()