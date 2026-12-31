from collections.abc import Awaitable, Callable, Iterable

from pydantic import BaseModel, Field, JsonValue, ValidationError

from harness.core.approval import ApprovalRecord
from harness.core.errors import HarnessError
from harness.core.limits import SessionUsage
from harness.core.messages import ImagePart, Message, Role, ToolCall
from harness.core.model import HarnessModel

DEFAULT_MAX_OUTPUT_CHARS = 40_000  # about 10k tokens; put this below the imports



class InvalidToolArguments(HarnessError):
    """The model sent arguments that do not fit the tool. The message is shown to the model."""

class SubagentRun(HarnessModel):
    """Which agent produced a tool result, and what it used. Logged with the result, never sent to the model."""
    agent: str
    session_id: str  # the agent's own session: its full history is saved there
    usage: SessionUsage

class ToolResult(HarnessModel):
    """Result of a tool call."""
    content: str
    is_error:bool = False
    approval: ApprovalRecord | None = None  # None: the tool needed no approval
    subagent: SubagentRun | None = None  # only for a call that ran another agent
    images: tuple[ImagePart, ...] = ()  # pictures the model gets together with the content

class ToolCallContext(HarnessModel):
    """Context of a given tool call.
    If in the future you may need more fields, pls add it here. tnx!
    """
    session_id: str
    turn_id: str
    call_id: str


type ToolHandler = Callable[
    [dict[str, JsonValue], ToolCallContext], Awaitable[ToolResult]]

# The one argument an approval is about, e.g. the command or the path. Raises InvalidToolArguments.
type ToolSubject = Callable[[dict[str, JsonValue]], str | None]
# What the call will change, for the approval question. Raises when the call cannot work, so nobody is asked about it.
type ToolPreview = Callable[[dict[str, JsonValue]], Awaitable[str]]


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
    needs_approval: bool = False  # ask even if the tool is read-only or only edits files
    edits_files: bool = False  # its only side effect is changing files in the workspace
    subject: ToolSubject | None = Field(default=None, exclude=True)
    preview: ToolPreview | None = Field(default=None, exclude=True)
    max_output_chars: int = Field(default=DEFAULT_MAX_OUTPUT_CHARS, ge=1)

def define_tool[A: BaseModel](
    *,
    name: str,
    description: str,
    args: type[A],
    handler: Callable[[A, ToolCallContext], Awaitable[ToolResult]],
    read_only: bool = False,
    concurrency_safe: bool = False,
    needs_approval: bool = False,
    edits_files: bool = False,
    subject: Callable[[A], str] | None = None,
    preview: Callable[[A], Awaitable[str]] | None = None,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> ToolSpec:
    """Build a tool from a pydantic model: one class gives the schema, the validation and the types."""

    def parse(raw: dict[str, JsonValue]) -> A:
        try:
            return args.model_validate(raw)
        except ValidationError as exc:
            raise InvalidToolArguments(_explain(name, exc)) from exc

    async def validated(raw: dict[str, JsonValue], ctx: ToolCallContext) -> ToolResult:
        try:
            parsed = parse(raw)
        except InvalidToolArguments as exc:
            return ToolResult(content=str(exc), is_error=True)
        return await handler(parsed, ctx)

    def subject_of(raw: dict[str, JsonValue]) -> str | None:
        parsed = parse(raw)  # also without a subject: the user is never asked about a broken call
        return subject(parsed) if subject is not None else None

    preview_of: ToolPreview | None = None
    if preview is not None:
        async def preview_of(raw: dict[str, JsonValue]) -> str:
            return await preview(parse(raw))

    return ToolSpec(
        name=name,
        description=description,
        input_schema=args.model_json_schema(),
        handler=validated,
        read_only=read_only,
        concurrency_safe=concurrency_safe,
        needs_approval=needs_approval,
        edits_files=edits_files,
        subject=subject_of,
        preview=preview_of,
        max_output_chars=max_output_chars,
    )


def _explain(name: str, exc: ValidationError) -> str:
    """Tell the model which argument is wrong, so it can fix the call."""
    problems = [
        f"- {'.'.join(str(part) for part in e['loc']) or 'arguments'}: {e['msg']}"
        for e in exc.errors(include_url=False, include_input=False)
    ]
    return "\n".join([f"Invalid arguments for tool `{name}`:", *problems, "Fix them and call the tool again."])


def _cap(result: ToolResult, limit: int) -> ToolResult:
    """Keep the start and the end: command output often has its error on the last lines."""
    text = result.content
    if len(text) <= limit:
        return result
    head = (limit + 1) // 2
    tail = limit - head
    marker = f"\n\n[... {len(text) - limit} characters removed; narrow the request to see them ...]\n\n"
    return result.model_copy(update={"content": text[:head] + marker + text[len(text) - tail:]})


async def run_handler(tool: ToolSpec, arguments: dict[str, JsonValue], ctx: ToolCallContext) -> ToolResult:
    """Failures become error results, so the model can react to them."""
    try:
        return await tool.handler(arguments, ctx)
    except HarnessError as exc:  # expected, e.g. a refused path: the message is written for the model
        return ToolResult(content=str(exc), is_error=True)
    except Exception as exc:  # noqa: BLE001 - a broken tool must not end the turn
        return ToolResult(content=f"{type(exc).__name__}: {exc}", is_error=True)

async def invoke_tool(
    tools: Iterable[ToolSpec],
    call: ToolCall,
    *,
    session_id: str,
    turn_id: str,
) -> ToolResult:
    """Run one tool call and cap its output."""
    tool = next((t for t in tools if t.name == call.name), None)
    if tool is None:
        return ToolResult(content=f"Unknown tool: {call.name!r}", is_error=True)

    ctx = ToolCallContext(session_id=session_id, turn_id=turn_id, call_id=call.id)
    result = await run_handler(tool, call.arguments, ctx)
    return _cap(result, tool.max_output_chars)


def tool_result_message(call: ToolCall, result: ToolResult) -> Message:
    """The TOOL message that answers ``call``.
    For alignments session and engines must both use this.
    """
    return Message(
        role=Role.TOOL,
        content=result.content,
        tool_call_id=call.id,
        is_error=result.is_error,
        images=result.images,
    )