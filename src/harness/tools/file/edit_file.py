import asyncio
import os
from difflib import SequenceMatcher
from itertools import pairwise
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

_DESCRIPTION: Final = """Replace text in an existing file. Read the file with read_file first.
Put all your changes to one file in one call: one item in `edits` for each place.
Copy each old_text exactly, with its indentation but without the line numbers. Each old_text must match \
exactly one place in the file as it is before this call: if it matches several, add the lines around it.
Edits must not overlap. They are made together, or none of them if one does not fit.
At most {max_edits} edits per call."""


class EditError(HarnessError):
    """The edit cannot be made. The message tells the model what to do instead."""


class EditFileLimits(HarnessModel):
    max_bytes: int = Field(ge=1)  # the whole file is loaded into memory
    diff_context_lines: int = Field(ge=0)  # unchanged lines shown around each change
    max_edits: int = Field(ge=1)  # per call


class TextEdit(HarnessModel):
    old_text: str = Field(min_length=1, description="The exact text to replace")
    new_text: str = Field(description="The text to put in its place; empty deletes old_text")


class EditFileArgs(HarnessModel):
    path: str = Field(min_length=1, description="File path, relative to the workspace root")
    edits: list[TextEdit] = Field(min_length=1, description="The changes, one for each place")


class _Change(HarnessModel):
    start: int  # the old text is before[start:end]
    end: int
    new_text: str


class _Edit(HarnessModel):
    """Checked changes that are not written yet. Sorted by position, not overlapping."""

    before: str
    changes: tuple[_Change, ...]

    @property
    def after(self) -> str:
        parts: list[str] = []
        done = 0
        for change in self.changes:
            parts += [self.before[done : change.start], change.new_text]
            done = change.end
        return "".join([*parts, self.before[done:]])

    @property
    def lines(self) -> list[int]:
        return [_line_at(self.before, change.start) for change in self.changes]


def edit_file_tool(workspace: Workspace, versions: FileVersions, limits: EditFileLimits) -> ToolSpec:
    async def handler(args: EditFileArgs, ctx: ToolCallContext) -> ToolResult:
        path = workspace.resolve_for_write(args.path)
        lines = await asyncio.to_thread(_apply, path, args, versions, limits)
        name = workspace.display(path)
        if len(lines) == 1:
            return ToolResult(content=f"Edited {name} at line {lines[0]}.")
        return ToolResult(content=f"Edited {name}: {len(lines)} changes, at lines {', '.join(map(str, lines))}.")

    async def preview(args: EditFileArgs) -> str:
        path = workspace.resolve_for_write(args.path)
        edit = await asyncio.to_thread(_plan, path, args, versions, limits)
        return _diff(workspace.display(path), edit, context=limits.diff_context_lines)

    return define_tool(
        name="edit_file",
        description=_DESCRIPTION.format(max_edits=limits.max_edits),
        args=EditFileArgs,
        handler=handler,
        edits_files=True,
        subject=lambda args: workspace.display(workspace.resolve_for_write(args.path)),
        preview=preview,
    )


def _apply(path: Path, args: EditFileArgs, versions: FileVersions, limits: EditFileLimits) -> list[int]:
    with versions.write_lock:
        # Checked again: the user may have changed the file while the approval question was open.
        edit = _plan(path, args, versions, limits)
        versions.remember(path, replace_file(path, edit.after.encode("utf-8")))
    return edit.lines


def _plan(path: Path, args: EditFileArgs, versions: FileVersions, limits: EditFileLimits) -> _Edit:
    """Every check happens here, so the user is never asked about an edit that cannot work."""
    if len(args.edits) > limits.max_edits:
        raise EditError(f"{len(args.edits)} edits in one call; the limit is {limits.max_edits}. Split them into two calls")
    if not path.is_file():
        raise EditError(f"file not found: {args.path!r}")
    if not versions.was_read(path):
        raise EditError(f"read {args.path!r} with read_file before you edit it")
    if not os.access(path, os.W_OK):  # os.replace would overwrite a read-only file without an error
        raise EditError(f"{args.path!r} is read-only")

    with path.open("rb") as file:
        stat = os.fstat(file.fileno())
        if not versions.is_current(path, stat):
            raise EditError(f"{args.path!r} has changed since you read it; read it again, then edit")
        if stat.st_size > limits.max_bytes:
            raise EditError(f"{args.path!r} is too large to edit: {stat.st_size} bytes, the limit is {limits.max_bytes}")
        data = file.read()
    try:
        text = data.decode("utf-8")  # strict: guessing would damage the rest of the file
    except UnicodeDecodeError as exc:
        raise EditError(f"{args.path!r} is not UTF-8 text, so it cannot be edited") from exc

    found: list[tuple[int, _Change]] = []
    for number, item in enumerate(args.edits, 1):
        which = f"edit {number}: " if len(args.edits) > 1 else ""  # the model must know which one to fix
        old, new = _with_line_endings_of(text, item.old_text, item.new_text)
        if old == new:
            raise EditError(f"{which}old_text and new_text are the same; nothing would change")
        places = _find_all(text, old)
        if not places:
            raise EditError(f"{which}old_text was not found in {args.path!r}; copy it exactly, without the line numbers")
        if len(places) > 1:
            lines = ", ".join(str(_line_at(text, place)) for place in places[:10])
            raise EditError(f"{which}old_text matches {len(places)} places (lines {lines}); add the lines around the one you mean")
        found.append((number, _Change(start=places[0], end=places[0] + len(old), new_text=new)))

    found.sort(key=lambda pair: pair[1].start)
    for (first, a), (second, b) in pairwise(found):
        if b.start < a.end:
            raise EditError(f"edits {min(first, second)} and {max(first, second)} overlap; make them one edit")
    return _Edit(before=text, changes=tuple(change for _, change in found))


def _with_line_endings_of(text: str, old: str, new: str) -> tuple[str, str]:
    """read_file shows \\r\\n as \\n, so the model cannot know that a file uses Windows line endings."""
    if "\r\n" in text:
        windows = _to_windows(old)
        if windows in text:
            return windows, _to_windows(new)
    return old, new


def _to_windows(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


def _find_all(text: str, part: str) -> list[int]:
    """Overlapping matches count too, which str.count() would miss."""
    places: list[int] = []
    place = text.find(part)
    while place != -1:
        places.append(place)
        place = text.find(part, place + 1)
    return places


def _line_at(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def _diff(name: str, edit: _Edit, *, context: int) -> str:
    """One part per change. Line numbers are those of the file before the edit."""
    return "\n\n".join(_diff_one(name, edit.before, change, context=context) for change in edit.changes)


def _diff_one(name: str, text: str, change: _Change, *, context: int) -> str:
    """Compares only the edited lines: difflib.unified_diff can mark a whole repetitive file as changed."""
    first = text.rfind("\n", 0, change.start) + 1
    last = text.find("\n", change.end)
    if last == -1:
        last = len(text)
    old = _lines(text[first:last])
    new = _lines(text[first : change.start] + change.new_text + text[change.end : last])
    above = _lines(text[:first])[:-1]  # the last item is the empty text after the final newline
    below = _lines(text[last + 1 :]) if last < len(text) else []

    shown = above[max(0, len(above) - context) :]
    out = [f"{name}, line {_line_at(text, change.start)}", *(f"  {line}" for line in shown)]
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            out += [f"  {line}" for line in old[i1:i2]]
        else:
            out += [f"- {line}" for line in old[i1:i2]]
            out += [f"+ {line}" for line in new[j1:j2]]
    return "\n".join([*out, *(f"  {line}" for line in below[:context])])


def _lines(text: str) -> list[str]:
    return [line.removesuffix("\r") for line in text.split("\n")]
