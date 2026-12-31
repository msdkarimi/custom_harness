from typing import Final

from harness.core import Message, ToolUseClearing

REMOVED_IMAGE: Final = (
    "[The picture was removed to save space. Do not describe it from memory: open it again if you need it.]"
)


class ImageProjector:
    """Keeps the newest pictures in the request. Older ones are replaced by a note.

    Pictures go in batches of ``most - keep``, never one by one: each removal changes the start of the
    request, and the provider's cache is lost from there on. The batch depends only on the number of
    pictures, so the next turn, which starts from the full history again, removes exactly the same ones.
    """

    server_edits: tuple[ToolUseClearing, ...] = ()

    def __init__(self, *, most: int, keep: int) -> None:
        if not 0 < keep < most:
            raise ValueError("need 0 < keep < most")
        self._most = most
        self._batch = most - keep

    def project(self, messages: tuple[Message, ...], *, context_tokens: int | None) -> tuple[Message, ...]:
        total = sum(len(m.images) for m in messages)
        if total <= self._most:
            return messages
        batches = -(-(total - self._most) // self._batch)  # rounded up
        remove = batches * self._batch

        out = list(messages)
        for i, m in enumerate(messages):  # oldest first
            if remove == 0:
                break
            if not m.images:
                continue
            gone = min(remove, len(m.images))
            remove -= gone
            out[i] = m.model_copy(update={"content": f"{m.content}\n{REMOVED_IMAGE}", "images": m.images[gone:]})
        return tuple(out)
