import asyncio
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Final, TextIO

from pydantic import Field

from harness.core import (
    HarnessModel,
    ToolCallContext,
    ToolResult,
    ToolSpec,
    define_tool,
)
from harness.tools.file.versions import FileVersions
from harness.tools.file.workspace import Workspace, WorkspaceError

_DESCRIPTION: Final = """Read a text file from the workspace. Each line is returned as: number, tab, text.
Returns at most {max_lines} lines. If there are more, the last line says which offset to continue from.
In a large file, read only the part you need."""


class ReadFileLimits(HarnessModel):
    """How much one read_file call may return."""

    max_lines: int = Field(ge=1)
    max_line_chars: int = Field(ge=1)
    max_chars: int = Field(ge=1)


class ReadFileArgs(HarnessModel):
    path: str = Field(min_length=1, description="File path, relative to the workspace root")
    offset: int = Field(default=1, ge=1, description="First line to read, included in the result; the first line is 1")
    limit: int | None = Field(default=None, ge=1, description="Maximum number of lines; omit for the tool's maximum")


def read_file_tool(workspace: Workspace, versions: FileVersions, limits: ReadFileLimits) -> ToolSpec:

    async def handler(args: ReadFileArgs, ctx: ToolCallContext) -> ToolResult:
        path = workspace.resolve(args.path)
        # File access blocks, so it runs in a thread; the event loop stays free.
        return await asyncio.to_thread(_read, path, args, versions, limits)

    return define_tool(
        name="read_file",
        description=_DESCRIPTION.format(max_lines=limits.max_lines),
        args=ReadFileArgs,
        handler=handler,
        read_only=True,
        concurrency_safe=True,
        # Above max_chars: this tool stops at a line by itself, so the general cap never cuts the middle.
        max_output_chars=limits.max_chars + limits.max_line_chars + 200,
    )


def _read(path: Path, args: ReadFileArgs, versions: FileVersions, limits: ReadFileLimits) -> ToolResult:
    if path.is_dir():
        raise WorkspaceError(f"{args.path!r} is a directory, not a file")
    if not path.is_file():
        raise WorkspaceError(f"file not found: {args.path!r}")

    with path.open("rb") as raw:
        if b"\0" in raw.read(8192): # read first 8KB
            raise WorkspaceError(f"{args.path!r} is a binary file")

    max_lines = min(args.limit or limits.max_lines, limits.max_lines)
    shown: list[str] = []
    chars = 0
    number = 0
    with path.open(encoding="utf-8", errors="replace") as file:
        for number, line in enumerate(_lines(file, limits.max_line_chars), start=1):
            versions.remember(path, os.fstat(file.fileno()))  # before reading: a later save must count as a change
            if number < args.offset:
                continue
            if len(shown) == max_lines or chars >= limits.max_chars:
                shown.append(f"[more lines: call read_file again with offset={number}]")
                break
            shown.append(f"{number}\t{line}")
            chars += len(shown[-1]) + 1

    if number == 0:
        return ToolResult(content="[the file is empty]")
    if not shown:
        raise WorkspaceError(f"offset {args.offset} is past the end: the file has {number} lines")
    return ToolResult(content="\n".join(shown))


def _lines(file: TextIO, max_chars: int) -> Iterator[str]:
    """Yield lines without their newline. A huge line (minified code) is cut and never fully loaded."""
    while chunk := file.readline(max_chars):
        cut = False
        part = chunk
        while part and not part.endswith("\n"):  # skip the rest of a long line
            part = file.readline(65_536) # so if line is cut, read next 65,536 chars(probably whole line!)
            cut = cut or bool(part.rstrip("\n"))
        yield chunk.rstrip("\n") + (" [line cut]" if cut else "")