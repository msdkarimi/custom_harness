from harness.core import Message, ToolUseClearing


class ServerToolUseClearing:
    """This is mostly for Anthropic server-side `clear_tool_uses`. Nothing changes locally: the history
    stays append-only (safe for thinking signatures); the API clears before the model reads it."""

    def __init__(self, config: ToolUseClearing) -> None:
        self._config = config

    @property
    def server_edits(self) -> tuple[ToolUseClearing, ...]:
        return (self._config,)

    def project(self, messages: tuple[Message, ...], *, context_tokens: int | None) -> tuple[Message, ...]:
        return messages