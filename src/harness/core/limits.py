from datetime import datetime
from enum import StrEnum
from typing import Protocol

from pydantic import Field

from harness.core.model import HarnessModel


class Severity(StrEnum):
    WARN = "warn"
    STOP = "stop"

class LimitViolation(HarnessModel):
    limit: str
    message: str
    severity: Severity = Severity.STOP

class SessionUsage(HarnessModel):
    turns: int = 0
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0
    started_at: datetime
    counters: dict[str, float] = Field(default_factory=dict) # for possible custom metrics

class SessionLimit(Protocol):
    @property
    def name(self) -> str:...
    def check(self, usage: SessionUsage, now: datetime) -> LimitViolation | None:...



