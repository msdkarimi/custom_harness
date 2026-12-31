import logging
import os
import re
import sys
import time
from pathlib import Path
from uuid import uuid4

from harness.core import HarnessError
from harness.sessions.locks import file_lock

if sys.platform == "darwin":
    import fcntl

logger = logging.getLogger(__name__)

SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


class InvalidSessionIdError(HarnessError):
    """Session id is unsafe to use as a directory name."""

def session_file(root: Path, session_id: str, file_name: str) -> Path:
    if not SESSION_ID_RE.fullmatch(session_id):
        raise InvalidSessionIdError(f"Invalid session id: {session_id!r}")
    return root / session_id / file_name

def fsync_durable(fd: int) -> None:
    """macOS fsync may stop at volatile drive caches"""
    os.fsync(fd)
    if sys.platform == "darwin":
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)


def fsync_dir(parent_dir:Path) -> None:
    """Make parent directory store_durable."""

    if sys.platform == "win32":  # windows cannot open a folder like a file, and it needs no such step
        return

    f_desc = os.open(parent_dir, os.O_RDONLY)
    try:
        fsync_durable(f_desc)
    finally:
        os.close(f_desc)


def append_line(path: Path, line: bytes, *, durable: bool = False) -> None:
    """Append one new line to jsonl file via exclusive lock."""
    # protecting chat history files from other users on the same machine
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    with file_lock(path):
        with open(path, "a+b") as file:
            size = file.seek(0, os.SEEK_END)  # move cursor to the end of the file.
            if size > 0:  # if file is not empty, generally to make sure that the "\n" is not omitted.
                file.seek(size - 1)  # move cursor to the last byte
                if file.read(1) != b"\n":
                    logger.warning("Torn trailing line in %s; terminating it before append", path)
                    line = b"\n" + line
            file.write(line)  # handover to buffer
            file.flush()  # handover to os

            if durable:
                fsync_durable(file.fileno())  # handover to file itself.

        if durable:
            fsync_dir(path.parent)


def replace_file(path: Path, data: bytes) -> None:
    """Atomically replace a file under the exclusive lock (temp file → fsync → rename)."""

    # protecting chat history files from other users on the same machine
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with file_lock(path):
        # first clean up any residuals of temp files from any possible crash!
        for orphan in path.parent.glob(f"{path.name}.*.tmp"):
            orphan.unlink(missing_ok=True)

        tmp = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
        try:
            with open(tmp, "wb") as file:
                file.write(data)  # handover to buffer
                file.flush()  # handover to os
                fsync_durable(file.fileno())  # handover to the file itself, so a power cut loses nothing
            _rename_over(tmp, path)
            fsync_dir(path.parent)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

def _rename_over(tmp: Path, path: Path) -> None:
    """Windows refuses while another program, such as a virus scanner, has the file open. Wait a moment, then try again."""
    for wait in (0.05, 0.1, 0.2, 0.4):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if sys.platform != "win32":
                raise
            time.sleep(wait)
    os.replace(tmp, path)