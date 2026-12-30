"""Session limits: count what a session used, and warn or stop when it uses too much."""

from collections.abc import Callable, Sequence
from datetime import datetime

from pydantic import Field

from harness.core import (
    Event,
    HarnessModel,
    HistoryCompacted,
    LimitViolation,
    SessionLimit,
    SessionUsage,
    Severity,
    ToolCallEnded,
    Usage,
    UsageReported,
)

type Measure = Callable[[SessionUsage, datetime], float]


class Prices(HarnessModel):
    """US dollars per million tokens, to compute ``SessionUsage.cost_usd``."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_read: float | None = Field(default=None, ge=0)  # None: the same as input

    def cost(self, usage: Usage) -> float:
        cached = min(usage.cache_read_tokens, usage.input_tokens)  # input_tokens includes the cached ones
        cache_price = self.input if self.cache_read is None else self.cache_read
        dollars = (usage.input_tokens - cached) * self.input + cached * cache_price + usage.output_tokens * self.output
        return dollars / 1_000_000


class UsageLimit:
    """A maximum for one number of the session. Warns once at ``warn_ratio`` of it, and stops at it."""

    def __init__(self, name: str, maximum: float, measure: Measure, *, unit: str, setting: str, warn_ratio: float) -> None:
        if maximum <= 0:
            raise ValueError(f"limit {name!r}: the maximum must be above 0")
        if not 0 < warn_ratio < 1:
            raise ValueError(f"limit {name!r}: warn_ratio must be between 0 and 1")
        self._name = name
        self._maximum = maximum
        self._measure = measure
        self._unit = unit
        self._setting = setting
        self._warn_ratio = warn_ratio

    @property
    def name(self) -> str:
        return self._name

    def check(self, usage: SessionUsage, now: datetime) -> LimitViolation | None:
        value = self._measure(usage, now)
        used = f"{_number(value)} of {_number(self._maximum)} {self._unit}"
        if value >= self._maximum:
            return LimitViolation(
                limit=self._name, severity=Severity.STOP,
                message=f"{self._name} limit reached: {used}. Start a new session, or raise {self._setting}.",
            )
        if value >= self._maximum * self._warn_ratio:
            return LimitViolation(limit=self._name, severity=Severity.WARN, message=f"{self._name}: {used} used.")
        return None


def standard_limits(
    *,
    turns: int | None = None,
    tool_calls: int | None = None,
    tokens: int | None = None,
    cost_usd: float | None = None,
    minutes: float | None = None,
    warn_ratio: float = 0.8,
) -> list[SessionLimit]:
    """The built-in limits. None leaves a limit out."""
    wanted: list[tuple[str, float | None, Measure, str, str]] = [
        ("turns", turns, lambda u, now: u.turns, "turns", "HARNESS_LIMIT_MAX_TURNS"),
        ("tool calls", tool_calls, lambda u, now: u.tool_calls, "tool calls", "HARNESS_LIMIT_MAX_TOOL_CALLS"),
        ("tokens", tokens, lambda u, now: u.input_tokens + u.output_tokens, "tokens", "HARNESS_LIMIT_MAX_TOKENS"),
        ("cost", cost_usd, lambda u, now: u.cost_usd, "USD", "HARNESS_LIMIT_MAX_COST_USD"),
        ("time", minutes, lambda u, now: (now - u.started_at).total_seconds() / 60, "minutes", "HARNESS_LIMIT_MAX_MINUTES"),
    ]
    return [
        UsageLimit(name, maximum, measure, unit=unit, setting=setting, warn_ratio=warn_ratio)
        for name, maximum, measure, unit, setting in wanted
        if maximum is not None
    ]


def count(usage: SessionUsage, event: Event, prices: Prices | None) -> SessionUsage | None:
    """``usage`` after ``event``, or None when the event uses nothing."""
    match event:
        case UsageReported():
            spent = Usage(
                input_tokens=event.input_tokens, output_tokens=event.output_tokens,
                cache_read_tokens=event.cache_read_tokens, cache_write_tokens=event.cache_write_tokens,
            )
            return _add(usage, spent, prices, steps=1)
        case HistoryCompacted(compaction=compaction):
            return _add(usage, compaction.usage, prices)  # the summary is a model call too
        case ToolCallEnded(result=result):
            usage = usage.model_copy(update={"tool_calls": usage.tool_calls + 1})
            return usage if result.subagent is None else _add_subagent(usage, result.subagent.usage)
        case _:
            return None

def _add_subagent(usage: SessionUsage, spent: SessionUsage) -> SessionUsage:
    """An agent's cost is already computed with the prices of its own model."""
    return usage.model_copy(update={
        "steps": usage.steps + spent.steps,
        "tool_calls": usage.tool_calls + spent.tool_calls,
        "input_tokens": usage.input_tokens + spent.input_tokens,
        "output_tokens": usage.output_tokens + spent.output_tokens,
        "cost_usd": usage.cost_usd + spent.cost_usd,
    })

def check(limits: Sequence[SessionLimit],
          usage: SessionUsage,
          now: datetime,
          warned: Sequence[str]) -> tuple[LimitViolation | None, list[LimitViolation]]:
    """The first limit that stops the session, and the warnings not given before."""
    stop: LimitViolation | None = None
    warnings: list[LimitViolation] = []
    for limit in limits:
        violation = limit.check(usage, now)
        if violation is None:
            continue
        if violation.severity is Severity.STOP:
            stop = stop or violation
        elif violation.limit not in warned:
            warnings.append(violation)
    return stop, warnings


def _add(usage: SessionUsage, spent: Usage, prices: Prices | None, *, steps: int = 0) -> SessionUsage:
    return usage.model_copy(update={
        "steps": usage.steps + steps,
        "input_tokens": usage.input_tokens + spent.input_tokens,
        "output_tokens": usage.output_tokens + spent.output_tokens,
        "cost_usd": usage.cost_usd + (prices.cost(spent) if prices else 0.0),
    })


def _number(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".") if value != int(value) else f"{int(value):,}"