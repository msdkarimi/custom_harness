import asyncio
import logging
from pathlib import Path

from harness.core import AnyEvent, Event, EventAdapter, ModelCallStarted, TextDelta
from harness.sessions.files import append_line, session_file

logger = logging.getLogger(__name__)


class JsonlEventLog:
    """Append-only log of session events, Never rewritten.
    TextDelta is skipped by default: AssistantMessageCompleted carries the full text.
    """

    def __init__(
        self,
        root: Path,
        *,
        file_name: str = "updates.jsonl",
        skip: tuple[type[Event], ...] = (TextDelta, ModelCallStarted),
        durable: bool = False,
    ) -> None:
        self._root = root
        self._file_name = file_name
        self._skip = skip
        self._durable = durable

    async def append(self, event: Event) -> None:
        if isinstance(event, self._skip):
            return
        path = session_file(self._root, event.session_id, self._file_name)
        line = event.model_dump_json().encode("utf-8") + b"\n"
        await asyncio.to_thread(append_line, path, line, durable=self._durable)

    async def load(self, session_id: str) -> tuple[AnyEvent, ...]:
        path = session_file(self._root, session_id, self._file_name)
        return await asyncio.to_thread(self._read, path)

    @staticmethod
    def _read(path: Path) -> tuple[AnyEvent, ...]:
        if not path.exists():
            return ()
        events: list[AnyEvent] = []
        lines = path.read_bytes().splitlines()
        for number, raw in enumerate(lines, start=1):
            if not raw.strip():
                continue
            try:
                events.append(EventAdapter.validate_json(raw))
            except ValueError:
                if number == len(lines):  # torn last line after a crash
                    logger.warning("Ignoring torn last line in %s", path)
                    break
                raise
        return tuple(events)