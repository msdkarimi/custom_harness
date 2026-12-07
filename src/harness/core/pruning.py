from typing import Literal, Protocol

from pydantic import Field

from harness.core.messages import Message
from harness.core.model import HarnessModel


class ToolUseClearing(HarnessModel):
    """Clear old tool results, keeping the most recent ``keep_tool_uses``.

    Provider-neutral. Used two ways:
    - client-side by ToolUseClearProjector (any provider);
    - server-side by ServerToolUseClearing: because Anthropic handles caches in different way than other
        servers/model providers.
    """

    trigger_type: Literal["input_tokens", "tool_uses"] = "input_tokens"
    trigger_value: int = Field(default=100_000, ge=1)
    keep_tool_uses: int = Field(default=3, ge=0)
    clear_at_least_tokens: int | None = Field(default=None, ge=1)  # skip small clears: not worth a cache miss
    exclude_tools: tuple[str, ...] = () # tools to be excluded during projection
    clear_tool_inputs: bool = False  # True means server-side only


class AppliedEdit(HarnessModel):
    """What a server-side edit cleared on one request, as the provider reported it.
    This is for servers like Anthropic.
    """

    kind: str  # e.g. "clear_tool_uses_20250919"
    cleared_tool_uses: int = Field(default=0, ge=0)
    cleared_input_tokens: int = Field(default=0, ge=0)


class RequestProjector(Protocol):
    """Shapes the messages for one model call. Never persisted. This will be used in the loop calls.

    Rules for every adapter:
    1. Only change TOOL message content. Never drop or reorder messages, never touch provider_blocks.
    2. Pure and deterministic: no I/O, clock or randomness.
    3. Idempotent: project(project(x)) == project(x). The loop keeps the projected
       list for the rest of the turn, so clears would not change order in a given turn (cache-friendly).
    4. Never touch the newest items the adapter promises to keep.
    """

    @property
    def server_edits(self) -> tuple[ToolUseClearing, ...]: ...

    def project(
        self, messages: tuple[Message, ...], *, context_tokens: int | None
    ) -> tuple[Message, ...]: ...


class HistoryPruner(Protocol):
    """Rewrites the stored history at each user message. The result is persisted.

    1. Only change TOOL message content. Never drop or reorder messages, never touch provider_blocks.
    2. Pure and deterministic: no I/O, clock or randomness.
    plus: sticky (never restores a cleared result) and never
    touches the current turn. ``rewrites_history`` True requires an event log
        otherwise there is risk of loss of possible data.
    """

    @property
    def rewrites_history(self) -> bool: ...

    def retain(
        self, messages: tuple[Message, ...], *, human_prompts: int, context_tokens: int | None
    ) -> tuple[tuple[Message, ...], int]: ...


class NoProjection:
    server_edits: tuple[ToolUseClearing, ...] = ()

    def project(self, messages: tuple[Message, ...], *, context_tokens: int | None) -> tuple[Message, ...]:
        return messages


class NoPruner:
    rewrites_history = False

    def retain(
        self, messages: tuple[Message, ...], *, human_prompts: int, context_tokens: int | None
    ) -> tuple[tuple[Message, ...], int]:
        return messages, 0
