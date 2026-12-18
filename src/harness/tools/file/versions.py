import os
import threading
from pathlib import Path


class FileVersions:
    """Remembers which version of each file the model has read. One per session, shared by the file tools."""

    def __init__(self) -> None:
        self._seen: dict[Path, tuple[int, int, int]] = {}
        self.write_lock = threading.Lock()  # hold it from the check to the write, so no edit gets lost

    def remember(self, path: Path, stat: os.stat_result) -> None:
        self._seen[path] = _version(stat)

    def was_read(self, path: Path) -> bool:
        return path in self._seen

    def is_current(self, path: Path, stat: os.stat_result) -> bool:
        return self._seen.get(path) == _version(stat)


def _version(stat: os.stat_result) -> tuple[int, int, int]:
    # Cheaper than a hash of the content. A file that was saved without changes only costs one more read.
    # st_ino helps us to understand if the file has been replaced, or not.
    return stat.st_mtime_ns, stat.st_size, stat.st_ino