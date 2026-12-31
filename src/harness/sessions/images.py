import asyncio
import hashlib
import os
import re
from pathlib import Path
from typing import Final
from uuid import uuid4

from harness.core import HarnessError, ImageStore, ImageType
from harness.sessions.files import SESSION_ID_RE, session_file

_FOLDER: Final = "images"
_ENDING: Final[dict[ImageType, str]] = {"image/png": "png", "image/jpeg": "jpg"}
_NAME_RE: Final = re.compile(r"[0-9a-f]{64}\.(png|jpg)")


class ImageFileError(HarnessError):
    """A saved picture that is missing, or a name that does not belong to this store."""


class FileImageStore:
    """Pictures as files: <root>/<session id>/images/<hash>.png. The history holds only that name.

    The name comes from the content, so the same picture is saved once and a file never changes.
    """

    def __init__(self, root: Path) -> None:
        self._root = root

    async def save(self, session_id: str, data: bytes, media_type: ImageType) -> str:
        name = f"{hashlib.sha256(data).hexdigest()}.{_ENDING[media_type]}"
        path = session_file(self._root, session_id, _FOLDER) / name
        await asyncio.to_thread(_write_once, path, data)
        return f"{session_id}/{_FOLDER}/{name}"

    async def load(self, file: str) -> bytes:
        path = self._path(file)
        try:
            return await asyncio.to_thread(path.read_bytes)
        except OSError as exc:
            raise ImageFileError(f"cannot read the saved picture {file}: {exc.strerror}") from exc

    def _path(self, file: str) -> Path:
        """The name comes from a history file, so it is checked before it is used as a path."""
        # TODO handle windows machine later
        parts = file.split("/")
        if (
            len(parts) != 3
            or not SESSION_ID_RE.fullmatch(parts[0])
            or parts[1] != _FOLDER
            or not _NAME_RE.fullmatch(parts[2])
        ):
            raise ImageFileError(f"not a saved picture: {file!r}")
        return self._root.joinpath(*parts)


def _write_once(path: Path, data: bytes) -> None:
    if path.is_file():
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)  # so a half-written picture never has the final name
    finally:
        tmp.unlink(missing_ok=True)


_check: ImageStore = FileImageStore(Path("."))
