import asyncio
from pathlib import Path

from harness.core import SessionMeta, SessionMetaStore
from harness.sessions.files import replace_file, session_file


class JsonSessionMetaStore:
    """One small JSON file per session, replaced atomically.
    so far since the only part of the code read/writes to the sessions no lock is required here.
    only each session modifies its metadata.
    """

    def __init__(self, root: Path, *, file_name: str = "meta.json") -> None:
        self._root = root
        self._file_name = file_name

    async def load(self, session_id: str) -> SessionMeta:
        path = session_file(self._root, session_id, self._file_name)
        return await asyncio.to_thread(self._read, path)

    async def save(self, session_id: str, meta: SessionMeta) -> None:
        path = session_file(self._root, session_id, self._file_name)
        await asyncio.to_thread(replace_file, path, meta.model_dump_json().encode("utf-8"))

    @staticmethod
    def _read(path: Path) -> SessionMeta:
        if not path.exists():
            return SessionMeta()
        return SessionMeta.model_validate_json(path.read_bytes())


_check: SessionMetaStore = JsonSessionMetaStore(Path("."))