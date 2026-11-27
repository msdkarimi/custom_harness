import asyncio
import fcntl
import logging
import os
import re
import shutil
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from harness.core import ConversationStore, HarnessError, Message

logger = logging.getLogger(__name__)


class InvalidSessionIdError(HarnessError):
    """Session id is unsafe to use as a directory name."""

class ChatHistoryReadError(HarnessError):
    """Chat history exists but is refused: not a regular file, or over a read limit."""





_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
QUARANTINE_SUFFIX = ".corrupt"

class JsonlConversationStore:
    def __init__(self,
                 root:Path,
                 *,
                 chat_file_name:str="chat_history.jsonl",
                 max_bytes: int | None = None,
                 max_items: int | None = None,
                 durable: bool = False,
                 ) -> None:

        if max_bytes is not None and max_bytes < 1:
            raise ValueError("store_max_bytes must be >= 1")
        if max_items is not None and max_items < 1:
            raise ValueError("store_max_items must be >= 1")

        self._durable = durable
        self._root = root
        self._chat_file_name = chat_file_name
        self._max_bytes = max_bytes
        self._max_items = max_items

    @staticmethod
    def _get_lock_path(path:Path)->Path:
        return path.with_name(path.name + ".lock")

    @staticmethod
    def _fsync_durable(fd: int) -> None:
        """macOS fsync may stop at volatile drive caches"""
        os.fsync(fd)
        if sys.platform == "darwin":
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)


    def _fsync_dir(self, parent_dir:Path) -> None:
        """Make parent directory store_durable."""
        f_desc = os.open(parent_dir, os.O_RDONLY)
        try:
            self._fsync_durable(f_desc)
        finally:
            os.close(f_desc)



    @staticmethod
    def _write_quarantine_copy(path: Path) -> None:
        """Keep the original bytes once, before a later rewrite drops the skipped lines."""
        quarantine = path.with_name(path.name + QUARANTINE_SUFFIX)
        if quarantine.exists():  # first copy wins; never overwrite the evidence
            return
        try:
            shutil.copy2(path, quarantine)
        except OSError:
            logger.warning("Failed to write quarantine copy %s", quarantine, exc_info=True)



    def _write_to_file(self, path:Path, line: bytes, *, durable:bool=False)->None:
        """Append one new line to jsonl file via exclusive lock."""
        # protecting chat history files from other users on the same machine
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = self._get_lock_path(path)

        with open(lock_path, 'ab') as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                with open(path, "a+b") as file:
                    size = file.seek(0, os.SEEK_END) # move cursor to the end of the file.
                    if size > 0: # if file is not empty, generally to make sure that the "\n" is not omitted.
                        file.seek(size-1) #move cursor to the last byte
                        if file.read(1) != b"\n":
                            logger.warning("Torn trailing line in %s; terminating it before append", path)
                            line = b"\n" + line
                    file.write(line) # handover to buffer
                    file.flush() # handover to os

                    if durable:
                        self._fsync_durable(file.fileno()) # handover to file itself.

                if durable:
                    self._fsync_dir(path.parent)
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)


    def _chat_history_file_path(self, session_id:str) -> Path:
        if not _SESSION_ID_RE.fullmatch(session_id):
            raise InvalidSessionIdError(f"Invalid session id: {session_id!r}")

        return self._root / session_id / self._chat_file_name


    async def append(self, session_id:str, message:Message)->None:

        path = self._chat_history_file_path(session_id)
        new_line = message.model_dump_json().encode("utf-8") + b"\n"

        await asyncio.to_thread(self._write_to_file, path, new_line, durable=self._durable)


    def _read_locked(self, path: Path) -> tuple[Message, ...]:
        info = path.lstat() # object containing metadata about the file.
        if not stat.S_ISREG(info.st_mode):
            raise ChatHistoryReadError(f"{path} is not a regular file")

        if self._max_bytes is not None and info.st_size > self._max_bytes:
            raise ChatHistoryReadError(
                f"{path} is {info.st_size} bytes; the read limit is {self._max_bytes}"
            )

        with open(path, "rb") as file:
            # Read at most limit + 1 bytes: the stat above can be stale, this cap cannot.
            data = file.read() if self._max_bytes is None else file.read(self._max_bytes + 1)
        if self._max_bytes is not None and len(data) > self._max_bytes:
            raise ChatHistoryReadError(f"{path} exceeds the {self._max_bytes}-byte read limit")

        messages: list[Message] = []
        skipped = 0
        first_skipped: int | None = None
        for line_number, line in enumerate(data.split(b"\n"), start=1):
            if not line.strip():
                continue
            try:
                messages.append(Message.model_validate_json(line))
            except ValidationError:
                skipped += 1
                if first_skipped is None:
                    first_skipped = line_number
                continue
            if self._max_items is not None and len(messages) > self._max_items:
                raise ChatHistoryReadError(f"{path} exceeds the {self._max_items}-message limit")

        if first_skipped is not None:
            self._write_quarantine_copy(path)
            logger.warning(
                "Skipped %d corrupt line(s) in %s (first at line %d); loaded %d; original kept as %s",
                skipped, path, first_skipped, len(messages), path.name + QUARANTINE_SUFFIX,
            )
        return tuple(messages)

    def _read_file(self, path_to_file:Path) -> tuple[Message, ...]:

        if not path_to_file.exists():
            return ()

        lock_path = self._get_lock_path(path_to_file)

        with open(lock_path, "ab") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_SH)
            try:
                return self._read_locked(path_to_file)
            except FileNotFoundError as exc:
                logger.debug("File %s not found. Error: %s", path_to_file, exc)
                return ()

            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)


    async def load(self, session_id:str)->tuple[Message, ...]:
        path = self._chat_history_file_path(session_id)
        return await asyncio.to_thread(self._read_file, path)

    @staticmethod
    def _remove_orphan_temp_files_if_any(path: Path) -> None:
        """Clean up any temp file from a crashed replace."""
        for orphan in path.parent.glob(f"{path.name}.*.tmp"):
            orphan.unlink(missing_ok=True)

    def _replace_locked(self, path: Path, data:bytes)->None:
        tmp_file_path = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
        try:
            with open(tmp_file_path, "wb") as tmp_file:
                tmp_file.write(data) # handover to buffer
                tmp_file.flush()  # handover to os
                self._fsync_durable(tmp_file.fileno())  # handover to file itself. we need to make it hardcode store_durable, just in case of any possible issue like electricity cut off all data would get lost :()

            os.replace(tmp_file_path, path)
            self._fsync_dir(path.parent)

        except BaseException: # also to cover ctrl+c
            tmp_file_path.unlink(missing_ok=True)
            raise



    def _replace_file(self, path:Path, data:bytes) -> None:
        # protecting chat history files from other users on the same machine
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

        lock_path = self._get_lock_path(path)

        with open(lock_path, "ab") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                self._remove_orphan_temp_files_if_any(path)
                self._replace_locked(path, data)
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)


    async def replace(self, session_id:str, messages:Sequence[Message])->None:

        path = self._chat_history_file_path(session_id)
        messages_in_bytes = b"".join(m.model_dump_json().encode('utf-8')+b'\n' for m in messages )
        await asyncio.to_thread(self._replace_file, path, messages_in_bytes)


_check: ConversationStore = JsonlConversationStore(Path("."))