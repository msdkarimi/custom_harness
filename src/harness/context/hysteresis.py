from harness.core import (
    HARD_CLEAR_PLACEHOLDER,
    Message,
    Role,
    clear_result,
    history_tokens,
    turn_ages,
)


class HysteresisPruner:
    """
    Clear the oldest tool results only when over the high mark, down to the low mark.
    History stays unchanged between rewrites, so the prompt cache keeps hitting.
    """

    rewrites_history = True

    def __init__(self,
                 *, window_tokens: int,
                 high: float = 0.5,
                 low: float = 0.3,
                 keep_last_turns: int = 3,
                 chars_per_token: int = 4) -> None:

        if not 0 < low < high <= 1:
            raise ValueError("need 0 < low < high <= 1")
        if keep_last_turns < 1:
            raise ValueError("keep_last_turns must be >= 1: the current turn is never touched")
        self.high_tokens = int(window_tokens * high)
        self.low_tokens = int(window_tokens * low)
        self._keep = keep_last_turns
        self._cpt = chars_per_token

    def retain(self,
               messages: tuple[Message, ...], *,
               human_prompts: int,
               context_tokens: int | None) -> tuple[tuple[Message, ...], int]:

        used = context_tokens if context_tokens is not None else history_tokens(messages, self._cpt)

        if used <= self.high_tokens:
            return messages, 0

        ages = turn_ages(messages)
        out, cleared = list(messages), 0
        for i, m in enumerate(messages):  # oldest first
            if used <= self.low_tokens:
                break
            if m.role is not Role.TOOL or ages[i] < self._keep or m.content == HARD_CLEAR_PLACEHOLDER:
                continue

            out[i] = clear_result(m)
            used -= max(0, history_tokens((m,), self._cpt) - history_tokens((out[i],), self._cpt))

            cleared += 1
        return (tuple(out) if cleared else messages), cleared