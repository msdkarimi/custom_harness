from harness.core import Message, RequestProjector, ToolUseClearing


class ChainProjector:
    """Run several projectors in order, e.g. AgeProjector then ToolUseClearProjector."""

    def __init__(self, *projectors: RequestProjector) -> None:
        if not projectors:
            raise ValueError("ChainProjector needs at least one projector")
        self._projectors = projectors

    @property
    def server_edits(self) -> tuple[ToolUseClearing, ...]:
        return tuple(edit for p in self._projectors for edit in p.server_edits)

    def project(self, messages: tuple[Message, ...], *, context_tokens: int | None) -> tuple[Message, ...]:
        for p in self._projectors:
            messages = p.project(messages, context_tokens=context_tokens)
        return messages