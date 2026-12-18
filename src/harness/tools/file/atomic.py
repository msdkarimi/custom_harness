import os
import shutil
import tempfile
from pathlib import Path


def replace_file(path: Path, data: bytes) -> os.stat_result:
    """Write a new file, then rename it to ``path``: a crash never leaves a half-written file."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data) #  write new data
            file.flush() # transfers python's buffered data to OS
            os.fsync(file.fileno()) # sends request to OS to sync data and file's meta data on persistent storage
        if path.exists():
            shutil.copymode(path, tmp)  # if file exists, copy the mode file into the new one
        else:
            tmp.chmod(0o644)  # otherwise, mkstemp makes a file that only its owner can read
        # capturing stat beforehand allows the caller to later compare the saved metadata with the current metadata
        # and detect external changes, subject to the limitations of metadata-based change detection.
        # so before the rename: a save by someone else right after it must count as a change
        stat = tmp.stat()
        # replace does 3 interesting things under the hood:
        # 1: os, removes the fd pointing to path
        # 2: os makes path to point to the new inod created by tmp
        # 3: removes tmp directory entry
        # finally if initial inod of path is not using by other processes(hard-link) it will be claimed.
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return stat