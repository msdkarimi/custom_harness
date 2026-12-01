from collections.abc import Sequence
from typing import Protocol

from harness.core.events import Event
from harness.core.messages import Message


class ConversationStore(Protocol):

    async def append(self, session_id:str, message:Message)->None:...
    async def load(self, session_id:str)->tuple[Message, ...]:...
    async def replace(self, session_id:str, messages: Sequence[Message])->None:...

class EventSink(Protocol):
    async def emit(self, event:Event)->None:...

class EventLog(Protocol):
    async def append(self, event: Event) -> None: ...