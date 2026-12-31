from collections.abc import Sequence
from typing import Protocol

from pydantic import Field

from harness.core.events import Event
from harness.core.limits import SessionUsage
from harness.core.messages import ImageType, Message
from harness.core.model import HarnessModel


class SessionMeta(HarnessModel):
    """Per-session state that is not part of the conversation."""
    user_id: str | None = None
    prompt_index: int = Field(default=0, ge=0)  # user prompts so far
    system_prompt: str | None = None  # frozen at the first turn
    context_tokens: int | None = Field(default=None, ge=0)  # last reported prompt size
    context_mark: int = Field(default=0, ge=0)  # history length when it was reported
    usage: SessionUsage | None = None  # what the session used so far; None before its first turn
    limits_warned: tuple[str, ...] = ()  # limits that already gave their warning


class ConversationStore(Protocol):

    async def append(self, session_id:str, message:Message)->None:...
    async def load(self, session_id:str)->tuple[Message, ...]:...
    async def replace(self, session_id:str, messages: Sequence[Message])->None:...


class ImageStore(Protocol):
    """Keeps the bytes of pictures outside the history. A saved picture never changes."""

    async def save(self, session_id: str, data: bytes, media_type: ImageType) -> str:
        """Returns the name for ImagePart.file."""
        ...

    async def load(self, file: str) -> bytes:
        """Raises HarnessError when the picture is gone."""
        ...

class EventSink(Protocol):
    async def emit(self, event:Event)->None:...

class EventLog(Protocol):
    async def append(self, event: Event) -> None: ...



class SessionMetaStore(Protocol):

    async def load(self, session_id: str) -> SessionMeta: ...
    async def save(self, session_id: str, meta: SessionMeta) -> None: ...