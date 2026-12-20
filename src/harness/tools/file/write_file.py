import asyncio
import difflib
import os
from pathlib import Path
from typing import Final

from pydantic import Field

from harness.core import (
    HarnessError,
    HarnessModel,
    ToolCallContext,
    ToolResult,
    ToolSpec,
    define_tool,
)
from harness.tools.file.atomic import replace_file
from harness.tools.file.versions import FileVersions
from harness.tools.file.workspace import Workspace

_DESCRIPTION: Final = """Create a text file, or replace all of an existing one, with `content`.
Missing folders are created. To replace an existing file, read it with read_file first.
For a small change in an existing file, use edit_file: sending the whole file again costs much more."""


class WriteError(HarnessError):
    """The file cannot be written. The message tells the model what to do instead."""


class WriteFileLimits(HarnessModel):
    max_bytes: int = Field(ge=1)  # of the new content, and of a file that is replaced
    diff_context_lines: int = Field(ge=0)  # unchanged lines shown around each change, in the question


class WriteFileArgs(HarnessModel):
    path: str = Field(min_length=1, description="File path, relative to the workspace root")
    content: str = Field(description="The whole new content of the file")


class _Write(HarnessModel):
    """A checked write that is not done yet."""

    before: str | None  # None: the file does not exist yet
    after: str  # with the line endings the file will have


def write_file_tool(workspace: Workspace, versions: FileVersions, limits: WriteFileLimits) -> ToolSpec:
    async def handler(args: WriteFileArgs, ctx: ToolCallContext) -> ToolResult:
        path = workspace.resolve_for_write(args.path)
        write = await asyncio.to_thread(_apply, path, args, versions, limits)
        name = workspace.display(path)
        if write.before == write.after:
            return ToolResult(content=f"{name} already has this content; nothing was written.")
        action = "Created" if write.before is None else "Replaced"
        return ToolResult(content=f"{action} {name} ({_count_lines(write.after)} lines).")

    async def preview(args: WriteFileArgs) -> str:
        path = workspace.resolve_for_write(args.path)
        write = await asyncio.to_thread(_plan, path, args, versions, limits)
        return _describe(workspace.display(path), write, context=limits.diff_context_lines)

    return define_tool(
        name="write_file",
        description=_DESCRIPTION,
        args=WriteFileArgs,
        handler=handler,
        edits_files=True,
        subject=lambda args: workspace.display(workspace.resolve_for_write(args.path)),
        preview=preview,
    )


def _apply(path: Path, args: WriteFileArgs, versions: FileVersions, limits: WriteFileLimits) -> _Write:
    with versions.write_lock:
        # Checked again: the user may have changed the file while the approval question was open.
        write = _plan(path, args, versions, limits)
        if write.before != write.after:
            path.parent.mkdir(parents=True, exist_ok=True)
            versions.remember(path, replace_file(path, write.after.encode("utf-8")))
    return write


def _plan(path: Path, args: WriteFileArgs, versions: FileVersions, limits: WriteFileLimits) -> _Write:
    """Every check happens here, so the user is never asked about a write that cannot work."""
    if "\0" in args.content:
        raise WriteError("content contains a null byte; write_file only writes text")
    if len(args.content.encode("utf-8")) > limits.max_bytes:
        raise WriteError(f"content is larger than {limits.max_bytes} bytes; split it into smaller files")
    if path.is_dir():
        raise WriteError(f"{args.path!r} is a folder, not a file")
    if not path.exists():
        _check_parents(path, args.path)
        return _Write(before=None, after=args.content)
    if not path.is_file():
        raise WriteError(f"{args.path!r} is not a regular file")
    if not versions.was_read(path):
        raise WriteError(f"{args.path!r} already exists; read it with read_file before you replace it")
    if not os.access(path, os.W_OK):  # os.replace would overwrite a read-only file without an error
        raise WriteError(f"{args.path!r} is read-only")

    with path.open("rb") as file:
        stat = os.fstat(file.fileno())
        if not versions.is_current(path, stat):
            raise WriteError(f"{args.path!r} has changed since you read it; read it again first")
        if stat.st_size > limits.max_bytes:
            raise WriteError(f"{args.path!r} is too large to replace: {stat.st_size} bytes, the limit is {limits.max_bytes}")
        data = file.read()
    if b"\0" in data[:8192]: # just to check initial content which might be header or binary file.
        raise WriteError(f"{args.path!r} is a binary file; write_file does not replace binary files")
    before = data.decode("utf-8", errors="replace")
    return _Write(before=before, after=_with_line_endings_of(before, args.content))


def _check_parents(path: Path, raw: str) -> None:
    """A missing folder is created; a file where a folder should be is an error."""
    for parent in path.parents:
        if parent.exists():
            if not parent.is_dir():
                raise WriteError(f"cannot create {raw!r}: {parent.name!r} is a file, not a folder")
            return


def _with_line_endings_of(before: str, content: str) -> str:
    """read_file shows \\r\\n as \\n, so keep a Windows file a Windows file."""
    if "\r\n" in before and "\r\n" not in content:
        return content.replace("\n", "\r\n")
    return content


def _describe(name: str, write: _Write, *, context: int) -> str:
    if write.before is None:
        return f"Create {name} ({_count_lines(write.after)} lines)\n\n{write.after}"
    if write.before == write.after:
        return f"{name} already has this content; nothing will change"
    diff = difflib.unified_diff(
        write.before.splitlines(), write.after.splitlines(),
        fromfile=f"{name} (now)", tofile=f"{name} (new)", n=context, lineterm="",
    )
    return f"Replace {name}\n" + "\n".join(diff)


def _count_lines(text: str) -> int:
    return text.count("\n") + (0 if not text or text.endswith("\n") else 1)