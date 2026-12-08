import asyncio
from collections.abc import AsyncGenerator
from typing import Protocol

from pydantic import ConfigDict, Field

from harness.core.events import Event
from harness.core.messages import Message
from harness.core.model import HarnessModel
from harness.core.tools import ToolSpec


class TurnContext(HarnessModel):
    """Everything that engine gets for given turn. Build by runtime not engine!"""

    model_config = ConfigDict(arbitrary_types_allowed=True) # in order to merge with Harnedd model

    user_id: str

    session_id: str
    turn_id : str

    system_prompt: str = ""
    messages: tuple[Message, ...] = ()

    tools: tuple[ToolSpec, ...] = ()
    max_steps: int = Field(default=50, ge=1)
    context_tokens: int | None = Field(default=None, ge=0)  # last known prompt size; None = unknown
    # allow runtime to tell the engin to stop!
    cancel: asyncio.Event = Field(default_factory=asyncio.Event, exclude=True)


class Engine(Protocol):
    """Port: run one turn and stream events."""

    @property
    def name(self) -> str:...

    def run_turn(self, ctx: TurnContext) -> AsyncGenerator[Event]:...

