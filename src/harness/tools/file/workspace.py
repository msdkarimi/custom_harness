import sys
from pathlib import Path
from typing import Final

from harness.core import HarnessError
from harness.tools.secret_files import is_secret

_NEVER_WRITE: Final = frozenset({".git"})

class WorkspaceError(HarnessError):
    """A path the tools may not use. The message is shown to the model."""


class Workspace:
    """The one folder that file tools may touch. Every path from the model goes through resolve()."""

    def __init__(self,
                 root: Path,
                 blocked: tuple[str, ...] = (),
                 skipped: tuple[str, ...] = (),
                 ) -> None:
        resolved = root.expanduser().resolve()
        if not resolved.is_dir():
            raise WorkspaceError(f"workspace is not a directory: {root}")
        self._root = resolved
        self._blocked = blocked # is for any file that is not secret, but we prefer to not send to server.
        self._skipped = frozenset(skipped)

    @property
    def skipped(self) -> frozenset[str]:
        """Names that list_dir and grep leave out. Not a safety rule: read_file can still open them."""
        return self._skipped

    @property
    def root(self) -> Path:
        return self._root

    def resolve(self, raw: str) -> Path:
        """Turn a model-supplied path into a safe absolute one. The file may not exist yet."""
        if "\0" in raw:
            raise WorkspaceError("path contains a null byte")
        requested = self._root / raw  # an absolute `raw` replaces the root; the check below catches it

        if sys.platform == "win32" and any(":" in part for part in requested.parts[1:]):
              # Windows opens "key.pem::$DATA" as key.pem, but the name would not look like a secret file
            raise WorkspaceError(f"{raw!r} is not allowed: a file name cannot contain ':'")

        asked = requested.relative_to(self._root) if requested.is_relative_to(self._root) else requested
        real = requested.resolve()  # follows symlinks and removes ".."

        if not real.is_relative_to(self._root):
            raise WorkspaceError(f"{raw!r} is outside the workspace")

        if any(is_secret(p, extra=self._blocked) for p in (asked, real.relative_to(self._root))):
            raise WorkspaceError(f"{raw!r} is blocked: it may contain secrets or private data")
        return real

    def allows(self, path: Path) -> bool:
        """For list_dir and grep: skip a forbidden entry instead of failing."""
        try:
            self.resolve(str(path))
        except WorkspaceError:
            return False
        return True

    def display(self, path: Path) -> str:
        """The short path shown to the model, e.g. ``src/harness/main.py``."""
        return path.relative_to(self._root).as_posix()


    def resolve_for_write(self, raw: str) -> Path:
        """Like resolve(), for tools that change files."""
        path = self.resolve(raw)
        if any(part.lower() in _NEVER_WRITE for part in path.relative_to(self._root).parts):
            raise WorkspaceError(f"{raw!r} belongs to git and must not be edited")
        return path
