from harness.core import (
    HARD_CLEAR_PLACEHOLDER,
    Message,
    Role,
    ToolUseClearing,
    clear_result,
    history_tokens,
)


class ToolUseClearProjector:
    """Client-side `clear_tool_uses` for any provider.

    Counts tool uses, not user turns, so it also shrinks one long agentic turn
    (40 file reads after one prompt), which the age strategies never touch.
    With `clear_at_least_tokens` it clears in batches; the loop keeps the projected
    list, so a batch stays cleared for the rest of the turn.
    """

    server_edits = () # there is no server edits, since it is ment to be done by client.

    def __init__(self,
                 config: ToolUseClearing,
                 *, chars_per_token: int = 4) -> None:
        if config.clear_tool_inputs:
            # Editing assistant tool calls locally would desync them from provider_blocks.
            raise ValueError("clear_tool_inputs is server-side only")
        self._c = config
        self._cpt = chars_per_token

    def project(self,
                messages: tuple[Message, ...],
                *, context_tokens: int | None) -> tuple[Message, ...]:

        results = [i for i, m in enumerate(messages) if m.role is Role.TOOL]
        if not self._triggered(messages, results, context_tokens):
            return messages
        # triggered -> clear the tool args
        names = {call.id: call.name for m in messages for call in m.tool_calls}
        candidates = results[: max(0, len(results) - self._c.keep_tool_uses)]
        to_clear = [
            i for i in candidates
            if messages[i].content != HARD_CLEAR_PLACEHOLDER
            and names.get(messages[i].tool_call_id or "") not in self._c.exclude_tools
        ]
        if not to_clear:
            return messages

        freed = sum(self._tokens(messages[i]) for i in to_clear)
        if self._c.clear_at_least_tokens is not None and freed < self._c.clear_at_least_tokens:
            return messages  # not worth breaking the cache yet

        out = list(messages)
        for i in to_clear:
            out[i] = clear_result(messages[i])
        return tuple(out)

    def _triggered(self,
                   messages: tuple[Message, ...],
                   results: list[int],
                   context_tokens: int | None) -> bool:

        if self._c.trigger_type == "tool_uses":
            return len(results) > self._c.trigger_value
        used = context_tokens if context_tokens is not None else history_tokens(messages, self._cpt)
        return used > self._c.trigger_value

    def _tokens(self, message: Message) -> int:
        cleared = clear_result(message)
        return max(0, history_tokens((message,), self._cpt) - history_tokens((cleared,), self._cpt))