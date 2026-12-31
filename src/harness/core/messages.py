from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import Field, JsonValue, model_validator

from harness.core.model import HarnessModel


class Role(StrEnum):
    """Message Roles."""
    SYSTEM = "system"
    USER = "user"
    TOOL = "tool"
    ASSISTANT = "assistant"


class ToolCall(HarnessModel):
    """ToolCall message."""
    id: str
    name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class MessageOrigin(StrEnum):
    HUMAN = "human"
    SYSTEM_REMINDER = "system_reminder"
    INTERJECTION = "interjection"
    AGENT_MESSAGE = "agent_message"   # a sub-agent's task from its parent
    AUTO_CONTINUE = "auto_continue"
    COMPACTION = "compaction"


class ProviderBlocks(HarnessModel):
    """An assistant turn exactly as one provider returned it.

    Opaque to the harness: never edited, never pruned. Only the adapter for
    ``provider`` reads it, to replay the turn byte-for-byte (thinking blocks,
    signatures, block order).
    """
    provider: str                               # e.g. "anthropic", "openai", ...
    blocks: tuple[dict[str, JsonValue], ...] # these blocks are related to reasoning and thinking

type ImageType = Literal["image/png", "image/jpeg"]

class ImagePart(HarnessModel):
    """A picture that belongs to a message. The bytes are in an ImageStore; the history holds only this."""
    file: str = Field(min_length=1)  # the name the ImageStore gave it
    media_type: ImageType
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    tokens: int = Field(ge=0)  # estimate of what it costs in the model's context

class Message(HarnessModel):
    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    is_error: bool = False  # only for TOOL messages: the tool call failed
    origin: MessageOrigin | None = None
    provider_blocks: ProviderBlocks | None = None  # this is only meant to be used only by ASSISTANT
    images: tuple[ImagePart, ...] = ()  # only for TOOL messages: what the tool shows the model



    @model_validator(mode="before")
    @classmethod
    def _normalise_origin(cls, data: Any) -> Any:
        """USER messages default to HUMAN; other roles never carry an origin."""
        if not isinstance(data, dict):
            return data
        role = data.get("role")
        if role in (Role.USER, Role.USER.value):
            return {**data, "origin": data.get("origin") or MessageOrigin.HUMAN}

        return {**data, "origin": None}


    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if self.role is Role.ASSISTANT and not self.content and not self.tool_calls:
            raise ValueError("assistant message needs content or tool_calls")
        if self.role is Role.TOOL and self.tool_call_id is None:
            raise ValueError("tool message needs tool_call_id")
        if self.role is not Role.ASSISTANT and self.tool_calls:
            raise ValueError("only assistant messages can have tool_calls")
        if self.is_error and self.role is not Role.TOOL:
            raise ValueError("only tool messages can have is_error")
        if self.provider_blocks is not None and self.role is not Role.ASSISTANT:
            raise ValueError("only assistant messages can have provider_blocks")
        if self.images and self.role is not Role.TOOL:
            raise ValueError("only tool messages can have images")
        return self
