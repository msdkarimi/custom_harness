import asyncio
import os
from collections import deque
from pathlib import Path
from typing import Final

from pydantic import Field

from harness.core import (
    HarnessModel,
    ToolCallContext,
    ToolResult,
    ToolSpec,
    define_tool,
)
from harness.tools.entries import visible_entries
from harness.tools.file.workspace import Workspace, WorkspaceError

_DESCRIPTION: Final = """List a folder in the workspace as a tree. Folder names end with /.
Shows at most {max_entries} entries. A folder marked [N entries] was not opened: list it by its path to see inside.
Caches, installed packages, .git and files that may hold secrets are never shown."""


class ListDirArgs(HarnessModel):
    path: str = Field(default=".", min_length=1, description="Folder path, relative to the workspace root")


def list_dir_tool(workspace: Workspace, *, max_entries: int) -> ToolSpec:
    async def handler(args: ListDirArgs, ctx: ToolCallContext) -> ToolResult:
        folder = workspace.resolve(args.path)
        if not folder.exists():
            raise WorkspaceError(f"folder not found: {args.path!r}")
        if not folder.is_dir():
            raise WorkspaceError(f"{args.path!r} is a file, not a folder; use read_file")
        return ToolResult(content=await asyncio.to_thread(_list, workspace, folder, max_entries))

    return define_tool(
        name="list_dir",
        description=_DESCRIPTION.format(max_entries=max_entries),
        args=ListDirArgs,
        handler=handler,
        read_only=True,
        concurrency_safe=True,
    )


def _list(workspace: Workspace, folder: Path, max_entries: int) -> str:
    top = visible_entries(workspace, folder)
    if not top:
        return "[the folder is empty]"

    shown = top[:max_entries]
    budget = max_entries - len(shown)
    opened: dict[str, list[os.DirEntry[str]]] = {}
    notes: dict[str, str] = {}

    # Level by level, so one deep folder cannot use the whole budget before its neighbours are shown.
    queue = deque(shown)
    while queue:
        entry = queue.popleft()
        if not entry.is_dir(follow_symlinks=False):  # a linked folder is never opened: it could loop
            continue
        try:
            children = visible_entries(workspace, Path(entry.path))
        except OSError:
            notes[entry.path] = " [not readable]"
            continue
        if len(children) > budget:
            notes[entry.path] = f" [{len(children)} entries]"
            continue
        budget -= len(children)
        opened[entry.path] = children
        queue.extend(children)

    lines = _render(shown, opened, notes, depth=0)
    if len(shown) < len(top):
        lines.append(f"[{len(top) - len(shown)} more entries not shown]")
    return "\n".join(lines)


def _render(
    entries: list[os.DirEntry[str]], opened: dict[str, list[os.DirEntry[str]]], notes: dict[str, str], *, depth: int
) -> list[str]:
    lines: list[str] = []
    for entry in entries:
        slash = "/" if Path(entry.path).is_dir() else ""  # unlike entry.is_dir(), never fails on a broken link
        lines.append(f"{'  ' * depth}{entry.name}{slash}{notes.get(entry.path, '')}")
        lines += _render(opened.get(entry.path, []), opened, notes, depth=depth + 1)
    return lines