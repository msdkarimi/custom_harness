import asyncio
from collections.abc import AsyncGenerator

from harness.core import (
    AssistantMessageCompleted,
    Event,
    Message,
    Role,
    TextDelta,
    TurnContext,
)
from harness.engines.base import BaseEngine
from harness.engines.utils import chunk_text

NOTHING_TO_ECHO = "(nothing to echo)"

class EchoEngine(BaseEngine):

    name = "echo"


    def __init__(self,
                 *,
                 delay:float=0.1,
                 chunk_size:int=5
                 ):
        super().__init__()
        if delay < 0:
            raise ValueError("delay must be >= 0")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")

        self._delay = delay
        self._chunk_size = chunk_size


    async def _run(self, ctx:TurnContext) -> AsyncGenerator[Event]:

        reply = f"echo: {ctx.messages[-1].content}" if ctx.messages else NOTHING_TO_ECHO

        for chunk in chunk_text(reply, self._chunk_size):
            if self._delay:
                await asyncio.sleep(self._delay)
            yield TextDelta(text=chunk)


        yield AssistantMessageCompleted(message=Message(role=Role.ASSISTANT, content=reply))



