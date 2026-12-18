"""grep: search file contents with ripgrep, running as a separate process that can always be stopped."""

import asyncio
import os
from asyncio.subprocess import DEVNULL, PIPE
from contextlib import suppress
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
from harness.tools.file.workspace import Workspace, WorkspaceError

_DESCRIPTION: Final = """Search file contents in the workspace with a regular expression (ripgrep syntax).
Returns each file path, then its matching lines as number:text. Use read_file to see the lines around a match.
Stops after {max_matches} matches. Skips binary files, large files, files ignored by git and files that may hold secrets.
To search for literal text, escape special characters: foo\\(bar\\)"""


class GrepLimits(HarnessModel):
    """How much one grep call may search and return."""

    max_matches: int = Field(ge=1)
    max_line_chars: int = Field(ge=1)
    max_file_bytes: int = Field(ge=1)
    max_output_chars: int = Field(ge=1)
    timeout_secs: float = Field(gt=0)


class GrepArgs(HarnessModel):
    pattern: str = Field(min_length=1, description="Regular expression to search for")
    path: str = Field(default=".", min_length=1, description="File or folder to search, relative to the workspace root")
    glob: str | None = Field(default=None, min_length=1, description="Only search files that match, e.g. *.py")
    ignore_case: bool = Field(default=False, description="Treat upper and lower case as equal")


def grep_tool(workspace: Workspace, limits: GrepLimits, *, command: str) -> ToolSpec:
    async def handler(args: GrepArgs, ctx: ToolCallContext) -> ToolResult:
        # make sure we are in the right work space.
        path = workspace.resolve(args.path)
        if not path.exists():
            raise WorkspaceError(f"path not found: {args.path!r}")
        argv = [command, *_options(args, workspace, limits), "--", workspace.display(path)]
        return ToolResult(content=await _search(argv, workspace, limits))

    return define_tool(
        name="grep",
        description=_DESCRIPTION.format(max_matches=limits.max_matches),
        args=GrepArgs,
        handler=handler,
        read_only=True,
        concurrency_safe=True,
        # grep stops by itself. The extra room (one line, one path, the note) keeps the general cap from cutting the middle.
        max_output_chars=limits.max_output_chars + limits.max_line_chars + 5_000,
    )


def _options(args: GrepArgs, workspace: Workspace, limits: GrepLimits) -> list[str]:
    options = [
        "--no-config",  # a personal ripgrep config must not change the results
        "--no-messages",  # unreadable files are skipped silently
        "--color=never",
        "--no-heading",
        "--with-filename",
        "--line-number",
        "--null",  # path, zero byte, number:text - safe even when the path contains ":"
        "--hidden",  # .github and similar; skipped_names removes .git
        "--sort=path",  # the same search always gives the same answer
        f"--max-columns={limits.max_line_chars}",
        "--max-columns-preview",
        f"--max-filesize={limits.max_file_bytes}",
        # "--name=value" in one piece: text from the model can never become an option of its own
        f"--regexp={args.pattern}",
    ]
    if args.ignore_case:
        options.append("--ignore-case")
    if args.glob is not None:
        options.append(f"--glob={args.glob}")
    options += [f"--glob=!{name}" for name in sorted(workspace.skipped)]  # last, so it wins over the model's glob
    return options


async def _search(argv: list[str], workspace: Workspace, limits: GrepLimits) -> str:
    try:
        process = await asyncio.create_subprocess_exec(
            *argv, cwd=workspace.root, stdin=DEVNULL, stdout=PIPE, stderr=PIPE,
            limit=limits.max_line_chars * 8 + 65_536,  # the longest line ripgrep can print
        )
    except FileNotFoundError:
        raise HarnessError(f"grep is not available: {argv[0]!r} (ripgrep) is not installed") from None
    assert process.stdout is not None

    result = _Matches(workspace)
    note = ""
    finished = False
    try:
        async with asyncio.timeout(limits.timeout_secs):
            async for raw in process.stdout:
                if result.count == limits.max_matches or result.chars >= limits.max_output_chars:
                    note = f"[stopped after {result.count} matches: narrow the pattern, path or glob]"
                    break
                result.add(raw)
            else:
                finished = True
    except TimeoutError:
        note = f"[stopped after {limits.timeout_secs:g}s, results are incomplete: narrow the path or glob]"
    finally:  # also when the user cancels the turn: never leave a search running
        if not finished:
            # handle edge case of termination/killing a process
            with suppress(ProcessLookupError):
                process.kill()
        # drain stdout or stderr nad wait for child process to terminate
        _, stderr = await process.communicate() # (stdout_bytes, stderr_bytes)

    if finished and not result.count and process.returncode != 1 and stderr:  # 1 means "no matches"
        raise HarnessError(f"grep failed: {stderr.decode(errors='replace').strip()[:2_000]}")
    return "\n".join([*(result.lines or ["[no matches]"]), *([note] if note else [])])


class _Matches:
    """Handles the ripgrep's output, thanks to workspace unallowed files will not be included."""

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace
        self._file: bytes | None = None
        self._allowed = False
        self.lines: list[str] = []
        self.count = 0
        self.chars = 0

    def add(self, raw: bytes) -> None:
        file, separator, match = raw.rstrip(b"\r\n").partition(b"\0")
        if not separator:
            return  # a remark from ripgrep, e.g. "binary file matches"
        if file != self._file:
            self._file = file
            path = self._workspace.root / os.fsdecode(file)
            self._allowed = self._workspace.allows(path)
            if self._allowed:
                self._append(self._workspace.display(Path(os.path.normpath(path))))
        if self._allowed:
            self._append(match.decode(errors="replace")) # unknow char will be <?>
            self.count += 1

    def _append(self, line: str) -> None:
        self.lines.append(line)
        self.chars += len(line) + 1