from typing import Protocol

from pydantic import Field

from harness.core.errors import HarnessError
from harness.core.messages import Message
from harness.core.model import HarnessModel
from harness.core.provider import ModelRequest, Usage


class CompactionError(HarnessError):
    """No usable summary. The history stays as it was."""


class Compaction(HarnessModel):
    """The oldest ``removed`` messages are replaced by ``replacement``; the newer ones stay word for word."""

    removed: int = Field(ge=1)
    replacement: tuple[Message, ...] = Field(min_length=1)
    tokens_before: int | None = Field(default=None, ge=0)  # None: the size was not known
    usage: Usage = Field(default_factory=Usage)  # what the summary itself cost
    duration_ms: int = Field(default=0, ge=0)

    def apply(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        return (*self.replacement, *messages[self.removed :])


class Compactor(Protocol):
    """Port: make a long history short enough to continue with. Never writes to the store."""

    def plan(self, messages: tuple[Message, ...], *, context_tokens: int | None, force: bool = False) -> int:
        """How many of the oldest messages to replace. 0: not needed yet, or nothing to gain.

        ``force``: the provider refused the request as too long, so the size estimate was wrong.
        """
        ...

    async def compact(self, request: ModelRequest, *, remove: int, context_tokens: int | None) -> Compaction:
        """``request`` is the model call that would be too long. Raises CompactionError or ProviderError."""
        ...