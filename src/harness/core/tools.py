from collections.abc import Awaitable, Callable, Iterable

from pydantic import Field, JsonValue

from harness.core.model import HarnessModel
from harness.core.messages import Message, Role, ToolCall


class ToolResult(HarnessModel):
    """Result of a tool call."""
    content: str
    is_error:bool = False

class ToolCallContext(HarnessModel):
    """Context of a given tool call.
    If in the future you may need more fields, pls add it here. tnx!
    """
    session_id: str
    turn_id: str
    call_id: str


type ToolHandler = Callable[
    [dict[str, JsonValue], ToolCallContext], Awaitable[ToolResult]]

class ToolSchema(HarnessModel):
    """Schema for given tool."""
    name: str
    description: str
    input_schema: dict[str, JsonValue]

class ToolSpec(HarnessModel):
    """Specification for given tool."""
    name: str = Field(description="name of the tool")
    description: str = Field(description="description of the tool")
    input_schema: dict[str, JsonValue]
    handler: ToolHandler = Field(exclude=True) # functions are not json serializable.
    source: str = "builtin" # other possible values: mcp, skill,...
    read_only: bool = False
    concurrency_safe: bool = False
    needs_approval: bool = False


async  def invoke_tool(
        tools: Iterable[ToolSpec],
        call: ToolCall,
        *,
        session_id: str,
        turn_id: str,
)->ToolResult:
    """Invoke given tool if exists."""
    tool:ToolSpec | None = next((t for t in tools if t.name == call.name), None)

    if tool is None:
        return ToolResult(content=f"Unknown tool: {call.name!r}", is_error=True) # maybe llm has selected wrong name! :(

    ctx = ToolCallContext(session_id=session_id, turn_id=turn_id, call_id=call.id)

    try:
        return await tool.handler(call.arguments, ctx)
    except Exception as exc: # noqa: BLE001
        return ToolResult(content=f"{type(exc).__name__}, {exc}", is_error=True)


def tool_result_message(call: ToolCall, result: ToolResult) -> Message:
    """The TOOL message that answers ``call``.
    For alignments session and engines must both use this.
    """
    return Message(
        role=Role.TOOL,
        content=result.content,
        tool_call_id=call.id,
        is_error=result.is_error,
    )