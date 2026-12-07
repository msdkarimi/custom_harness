from harness.core import Message, PruningPolicy, project_for_request, prune_retained


class AgeProjector:
    """
    `prune_conversation`: past the trigger, soft-trim/hard-clear by user-turn age.
    Changes only at a user message, so one cache miss per user turn at most.
    """

    server_edits = ()

    def __init__(self, policy: PruningPolicy) -> None:
        self._policy = policy

    @property
    def trigger_tokens(self) -> int:
        return int(self._policy.context_window_tokens * self._policy.trigger_ratio)

    def project(self,
                messages: tuple[Message, ...],
                *, context_tokens: int | None) -> tuple[Message, ...]:
        return project_for_request(messages, self._policy, context_tokens=context_tokens)


class AgePruner:
    """`prune_retained_conversation`: hard-clear results older than N real prompts."""

    rewrites_history = True

    def __init__(self, policy: PruningPolicy) -> None:
        self._policy = policy

    def retain(self,
               messages: tuple[Message, ...],
               *, human_prompts: int,
               context_tokens: int | None) -> tuple[tuple[Message, ...], int]:
        return prune_retained(messages, self._policy, human_prompts=human_prompts)