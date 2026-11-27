from collections import defaultdict
from collections.abc import Sequence

from harness.core import ConversationStore, Message


class InMemoryConversationStore:

    """Keeps conversations in memory; for tests and short-lived sessions"""

    def __init__(self)->None:
        self._session_messages: dict[str, list[Message]] = defaultdict(list)

    async def append(self, session_id:str, message:Message)->None:
        self._session_messages[session_id].append(message)

    async def load(self, session_id:str)->tuple[Message, ...]:
        return tuple(self._session_messages.get(session_id, ()))


    async def replace(self, session_id:str, messages: Sequence[Message])->None:
        self._session_messages[session_id] = list(messages)


_check:ConversationStore = InMemoryConversationStore()