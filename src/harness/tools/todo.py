from enum import StrEnum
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

TODO_TOOL: Final = "todo_write"

_DESCRIPTION: Final = """Write your plan as a short todo list. The user sees it each time you change it.
Use it for work with 3 or more steps; skip it for simple questions and one-step changes.
- Send the whole list each time: items you leave out are removed.
- Mark an item in_progress when you start it and completed as soon as it is done, not all at the end.
- Keep one item in_progress at a time.
- Mark an item completed only when it really is done; if it failed or is blocked, keep it in_progress \
and add an item for what is needed.
- Use cancelled for an item you decided not to do.
At most {max_items} items of at most {max_chars} characters each."""


class TodoStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


_MARKS: Final = {
    TodoStatus.PENDING: "[ ]",
    TodoStatus.IN_PROGRESS: "[>]",
    TodoStatus.COMPLETED: "[x]",
    TodoStatus.CANCELLED: "[-]",
}


class TodoItem(HarnessModel):
    content: str = Field(min_length=1, description="The step, as a short sentence")
    status: TodoStatus = Field(default=TodoStatus.PENDING)


class TodoArgs(HarnessModel):
    todos: list[TodoItem] = Field(description="The whole list, in order. An empty list clears it.")


class TodoLimits(HarnessModel):
    max_items: int = Field(ge=1)
    max_item_chars: int = Field(ge=1)


def todo_tool(limits: TodoLimits) -> ToolSpec:
    async def handler(args: TodoArgs, ctx: ToolCallContext) -> ToolResult:
        _check(args.todos, limits)
        return ToolResult(content=format_todos(args.todos))

    return define_tool(
        name=TODO_TOOL,
        description=_DESCRIPTION.format(max_items=limits.max_items, max_chars=limits.max_item_chars),
        args=TodoArgs,
        handler=handler,
        read_only=True,  # changes nothing outside the conversation: no approval, also in read-only mode
    )


def format_todos(todos: list[TodoItem]) -> str:
    """The list as the model and the user see it."""
    if not todos:
        return "The todo list is empty."
    done = sum(item.status is TodoStatus.COMPLETED for item in todos)
    open_items = sum(item.status in (TodoStatus.PENDING, TodoStatus.IN_PROGRESS) for item in todos)
    lines = [f"Todo list ({done}/{len(todos)} done):"]
    lines += [f"{_MARKS[item.status]} {' '.join(item.content.split())}" for item in todos]
    if open_items == 0:
        lines.append("All items are closed.")
    return "\n".join(lines)


def _check(todos: list[TodoItem], limits: TodoLimits) -> None:
    """Raise with a message the model can act on."""
    if len(todos) > limits.max_items:
        raise HarnessError(
            f"the list has {len(todos)} items; the limit is {limits.max_items}. Merge small steps into larger ones."
        )
    too_long = [i for i, item in enumerate(todos, 1) if len(item.content) > limits.max_item_chars]
    if too_long:
        raise HarnessError(
            f"items {', '.join(map(str, too_long))} are longer than {limits.max_item_chars} characters. "
            "Keep each item short; put details in your messages."
        )
    duplicates = sorted({item.content for item in todos if sum(t.content == item.content for t in todos) > 1})
    if duplicates:
        raise HarnessError(f"items appear twice: {duplicates!r}. Each step must appear at most once.")
