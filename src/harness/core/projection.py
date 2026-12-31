"""Pruning old tool results.

Two uses of one policy:
- project_for_request: on a COPY for each model call (soft trim + hard clear), once
  the context is past the trigger. Never writes.
- prune_retained: hard-clear only, applied to the STORED model history after each
  user message. Safe because the event log keeps the original.
"""

from typing import Final, Self

from pydantic import Field, model_validator

from harness.core.messages import Message, Role
from harness.core.model import HarnessModel

HARD_CLEAR_PLACEHOLDER: Final = "[Tool result omitted — too old]"
SOFT_TRIM_SEPARATOR: Final = "\n\n[…trimmed…]\n\n"


class PruningPolicy(HarnessModel):
    enabled: bool = True
    context_window_tokens: int = Field(default=200_000, ge=1) # to be set by setting.
    trigger_ratio: float = Field(default=0.5, gt=0, le=1) # to be set by setting.
    chars_per_token: int = Field(default=4, ge=1)  # fallback estimate when no usage is known
    keep_last_turns: int = Field(default=3, ge=0) # to protect recent work
    hard_clear_after_turns: int = Field(default=10, ge=1) # when old result are dropped completely, to be set by setting.
    soft_trim_threshold: int = Field(default=4_000, ge=1) # Which middle-aged results get trimmed. Only large results are worth cutting
    soft_trim_head: int = Field(default=1_500, ge=0) # How much of the beginning of a trimmed result to keep.
    soft_trim_tail: int = Field(default=1_500, ge=0) # How much of the end to keep.

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.hard_clear_after_turns <= self.keep_last_turns:
            raise ValueError("hard_clear_after_turns must be greater than keep_last_turns")
        if self.soft_trim_head + self.soft_trim_tail >= self.soft_trim_threshold:
            raise ValueError("soft_trim_head + soft_trim_tail must be below soft_trim_threshold")
        # for idempotency of pruning
        if self.soft_trim_head + self.soft_trim_tail + len(SOFT_TRIM_SEPARATOR) >= self.soft_trim_threshold:
            raise ValueError("soft_trim_head + soft_trim_tail + separator must be below soft_trim_threshold")
        return self


NO_PRUNING: Final = PruningPolicy(enabled=False)

def clear_result(message: Message) -> Message:
    """The same tool message without what the tool returned, pictures included."""
    return message.model_copy(update={"content": HARD_CLEAR_PLACEHOLDER, "images": ()})


def _trim(text: str, head: int, tail: int) -> str:
    end = text[-tail:] if tail else ""
    return f"{text[:head]}{SOFT_TRIM_SEPARATOR}{end}"

def history_chars(messages: tuple[Message, ...]) -> int:
    total = 0
    for m in messages:
        total += len(m.content)
        for call in m.tool_calls:
            total += len(call.name) + len(str(call.arguments))
    return total

def history_tokens(messages: tuple[Message, ...], chars_per_token: int) -> int:
    """Estimate: the text by its length, plus the pictures, which have no length."""
    return history_chars(messages) // chars_per_token + sum(i.tokens for m in messages for i in m.images)

def turn_ages(messages: tuple[Message, ...]) -> list[int]:
    """counting: walk back, +1 at each USER item after the first one seen,  most recent user message should have age=0
    Every USER item counts, reminders included.
    """
    ages = [0] * len(messages)
    age = 0
    seen_user = False
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role is Role.USER:
            if seen_user:
                age += 1
            seen_user = True
        ages[i] = age
    return ages

def should_prune(
        messages: tuple[Message, ...],
        policy: PruningPolicy,
        context_tokens: int | None) -> bool:
    """total_tokens > context_window * policy.trigger_ratio, otherwise falls back to a char estimate."""
    if not policy.enabled:
        return False
    used = (
        context_tokens
        if context_tokens is not None
        else history_tokens(messages, policy.chars_per_token)
    )
    return used > policy.context_window_tokens * policy.trigger_ratio

def project_for_request(
    messages: tuple[Message, ...],
    policy: PruningPolicy = NO_PRUNING,
    *,
    context_tokens: int | None = None,) -> tuple[Message, ...]:
    """Messages for one model call. The input is never changed.
    maked requests smaller: so we will use fewer tokens, cost, context space
    every model call/step, triggers it, and it clears and trims.
    it's important to note that this projection is against KV cache, which leads to less cache usage and more $.
    """
    if not should_prune(messages, policy, context_tokens):
        return messages

    ages = turn_ages(messages)
    out = list(messages)
    for i, message in enumerate(messages):
        if message.role is not Role.TOOL or ages[i] < policy.keep_last_turns:
            continue
        if ages[i] >= policy.hard_clear_after_turns:
            out[i] = clear_result(message)
            continue
        if len(message.content) > policy.soft_trim_threshold:
            new = _trim(message.content, policy.soft_trim_head, policy.soft_trim_tail)
        else:
            continue
        if new != message.content:
            out[i] = message.model_copy(update={"content": new})
    return tuple(out)


def prune_retained(
        messages: tuple[Message, ...],
        policy: PruningPolicy,
        *, human_prompts: int) -> tuple[tuple[Message, ...], int]:
    """Hard-clear very old tool results in the stored chat_history.
    prune is permanent but the original events are in the event logs.
    when new user message arrives it will be triggered.

    The threshold grows by the number of non-human USER items, so reminders never make a
    result get cleared before `hard_clear_after_turns` real prompts.
    """
    if not policy.enabled or human_prompts < policy.hard_clear_after_turns:
        return messages, 0

    # these are synthetic messages, those the harness wrote them and put them in the user role,
    #   like reminders,interjections,...
    users = sum(1 for m in messages if m.role is Role.USER)
    threshold = policy.hard_clear_after_turns + max(0, users - human_prompts)

    ages = turn_ages(messages)
    out = list(messages)
    cleared = 0
    for i, message in enumerate(messages):
        if (
            message.role is Role.TOOL
            and ages[i] >= threshold
            and message.content != HARD_CLEAR_PLACEHOLDER
        ):
            out[i] = clear_result(message)
            cleared += 1
    return (tuple(out) if cleared else messages), cleared


def estimate_context_tokens(
    messages: tuple[Message, ...],
    *,
    reported: int | None,
    mark: int,
    chars_per_token: int,) -> int | None:
    """Last reported prompt size + a char estimate of what was added after it.

    mark is the history length right after the response that reported.
    reported. None means unknown: callers fall back to a full char estimate.
    """
    if reported is None or mark > len(messages):
        return None
    return reported + history_tokens(messages[mark:], chars_per_token)
