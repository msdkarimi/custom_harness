import json
from collections.abc import AsyncGenerator, Iterable
from enum import StrEnum
from typing import Literal, Protocol, Self

from pydantic import Field, JsonValue, model_validator

from harness.core.messages import Message, ProviderBlocks, ToolCall
from harness.core.model import HarnessModel
from harness.core.pruning import AppliedEdit, ToolUseClearing
from harness.core.tools import ToolResult, ToolSchema, ToolSpec

MAX_ARGS_IN_ERROR = 4_096
"""How much of the model's raw arguments to echo back in a parse-error result."""

# How long the model thinks before it answers. Not every model accepts every value.
type ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class ProviderStopReason(StrEnum):
    """Why the model stopped one response. Adapters map vendor values onto these."""

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    OTHER = "other"


class Usage(HarnessModel):
    """Token counts for one model response, normalised across providers.

    - ``input_tokens`` is the FULL prompt: uncached + cache reads + cache writes.
    - ``cache_read_tokens`` and ``cache_write_tokens`` are parts of ``input_tokens``;
      never add them to it again.

    For instance, Anthropic reports ``input_tokens`` without cached tokens, so its adapter must
    add ``cache_read_input_tokens`` and ``cache_creation_input_tokens`` to it.
    """

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_cache_is_part_of_input(self) -> Self:
        if self.cache_read_tokens + self.cache_write_tokens > self.input_tokens:
            raise ValueError("cache tokens are part of input_tokens and cannot exceed it")
        return self


class ModelRequest(HarnessModel):
    """Everything the provider needs for one model call (one loop step)."""

    model: str = Field(min_length=1)
    system_prompt: str = ""
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...] = ()
    max_tokens: int = Field(default=4096, ge=1)
    cache_key: str | None = None
    context_edits: tuple[ToolUseClearing, ...] = ()  # server-side; an adapter that can't send them must raise


class TextChunk(HarnessModel):
    """A piece of the assistant's reply text."""

    text: str


class InvalidArguments(HarnessModel):
    """The model's tool arguments could not be parsed."""

    raw: str
    error: str

class ToolCallReady(HarnessModel):
    """One complete tool call; the provider/adaptor has already assembled its arguments."""

    call: ToolCall
    invalid_arguments: InvalidArguments | None = None

    @model_validator(mode="after")
    def _check_arguments(self) -> Self:
        if self.invalid_arguments is not None and self.call.arguments:
            raise ValueError("a call with invalid_arguments must have empty arguments")
        return self

class ProviderRetrying(HarnessModel):
    """A retry is about to happen (only ever before any output).
    why before output: once text has streamed to the user, a retry would generate a different answer after the
     half-shown first one. So the rule is to retry only if nothing has been yielded yet
    """
    attempt: int
    delay: float
    error: str


class ProviderFinished(HarnessModel):
    """The end of one model response. Always the last event of a stream."""

    stop_reason: ProviderStopReason
    usage: Usage = Field(default_factory=Usage)
    refusal_detail: str | None = None  # adapter: stop_details category / explanation
    provider_blocks: ProviderBlocks | None = None  # the turn's raw blocks, for exact replay
    applied_edits: tuple[AppliedEdit, ...] = () # for serve-side edits of context, for models like Anthropic.


class Heartbeat(HarnessModel):
    """The stream is alive but produced nothing for the harness yet, because of long ongoing task,
        like thinking or writing into a file."""


type ProviderEvent = TextChunk | ToolCallReady | ProviderFinished | ProviderRetrying | Heartbeat


class ModelProvider(Protocol):
    """Streams provider's model response for a request.

    Contract for adapters:
    - Yield any number of ``TextChunk`` and ``ToolCallReady``, then exactly one
      ``ProviderFinished`` as the last event.
    - ``ToolCallReady`` carries a complete call; build it with ``tool_call_ready`` so
      invalid JSON becomes ``invalid_arguments`` instead of an exception.
    - Raise ``ProviderError`` for every vendor failure; never let vendor exceptions escape.
    - If request.context_edits is non-empty and the provider can't apply them, raise ProviderError(retryable=False).
        This is for scenarios like Openai that its API do not address `context_edits`, the error should be propagated
        otherwise harness believes old tool results are being cleared, while it is not the case.
    - Closing the stream early (``aclose``) must close the underlying connection.
    """

    def stream(self, request: ModelRequest) -> AsyncGenerator[ProviderEvent]: ...


def tool_schemas(tools: Iterable[ToolSpec]) -> tuple[ToolSchema, ...]:
    """What the model sees of each tool: its name, description and input schema, never the handler."""
    return tuple(
        ToolSchema(name=t.name, description=t.description, input_schema=t.input_schema)
        for t in tools
    )

def parse_tool_arguments(raw: str) -> tuple[dict[str, JsonValue], str | None]:
    """Parse a tool call's JSON arguments. Returns (arguments, error); on error, arguments is {}."""
    if not raw.strip():
        return {}, None  # a tool with no parameters may stream no argument text at all
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
    if not isinstance(value, dict):
        return {}, f"arguments must be a JSON object, got {type(value).__name__}"
    return value, None

def tool_call_ready(call_id: str, name: str, raw_arguments: str) -> ToolCallReady:
    """Build a ToolCallReady from streamed parts. Adapters use this, so every provider behaves the same."""
    arguments, error = parse_tool_arguments(raw_arguments)
    call = ToolCall(id=call_id, name=name, arguments=arguments)
    if error is None:
        return ToolCallReady(call=call)
    return ToolCallReady(call=call, invalid_arguments=InvalidArguments(raw=raw_arguments, error=error))


def invalid_arguments_result(name: str, invalid: InvalidArguments) -> ToolResult:
    """The error result the model sees for a call whose arguments did not parse.

    The raw arguments are echoed (capped), so the model can fix them instead of
    regenerating everything from scratch.
    """
    prefix = invalid.raw[:MAX_ARGS_IN_ERROR]
    lines = [
        f"Failed to parse arguments for tool `{name}`: {invalid.error}",
        "",
        "Your original arguments:",
        prefix,
    ]
    if len(prefix) < len(invalid.raw):
        lines.append("... (truncated)")
    lines += ["", "Please fix the arguments and call the tool again."]
    return ToolResult(content="\n".join(lines), is_error=True)