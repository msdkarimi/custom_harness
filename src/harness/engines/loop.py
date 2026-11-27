from collections.abc import AsyncGenerator
from harness.core import ModelProvider, Event, TurnContext
from harness.engines.base import BaseEngine


class LoopEngine(BaseEngine):
    def __init__(self, provider: ModelProvider, *, model: str, max_tokens: int = 4096):
        super().__init__()
        self._max_tokens = max_tokens
        self._provider = provider
        self._model = model


    async def _run (self, ctx:TurnContext)->AsyncGenerator[Event]:
        pass
