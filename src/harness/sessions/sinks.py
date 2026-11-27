from harness.core import Event, EventSink


class NullEventSink:
    """Discard every event, could be used when no telemetry is needed"""

    async def emit(self, event: Event) -> None:
        return


_check:EventSink = NullEventSink()