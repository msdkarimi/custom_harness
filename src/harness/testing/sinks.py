from harness.core import Event, EventSink


class ListEventSink:
    """Records every event in order; for tests."""

    def __init__(self)->None:
        self.events:list[Event] = []

    async def emit(self, event: Event)->None:
        self.events.append(event)


_check:EventSink = ListEventSink()