import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

_RETRY_SECS: Final = 0.05


@contextmanager
def file_lock(path: Path, *, shared: bool = False) -> Iterator[None]:
    """Wait for the lock of ``path`` and hold it. The lock is a file of its own: <name>.lock.

    ``shared`` is for readers: several tools may read at once. On Windows they wait for each other, which is only slower.
    """
    with open(path.with_name(path.name + ".lock"), "ab") as lock_file:
        fd = lock_file.fileno()
        _lock(fd, shared=shared)
        try:
            yield
        finally:
            _unlock(fd)


if sys.platform == "win32":

    def _lock(fd: int, *, shared: bool) -> None:
        while True:
            os.lseek(fd, 0, os.SEEK_SET)  # msvcrt locks from the current position: always take the first byte
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except PermissionError:  # someone else holds it
                time.sleep(_RETRY_SECS)

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:

    def _lock(fd: int, *, shared: bool) -> None:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)