import asyncio
import sys
from collections.abc import Callable

if sys.platform != "win32":
    import termios


class Terminal:
    """The only reader of stdin. The chat prompt and the approval question share it.

    A thread blocked in input() cannot be stopped. When Ctrl-C cancels a question, its read stays open,
    and the next question takes it over; a second thread would compete for the same line.
    """

    def __init__(self, read: Callable[[], str] = input) -> None:
        self._read = read
        self._pending: asyncio.Future[str | None] | None = None

    async def read_line(self) -> str | None:
        """The next chat message, or None at the end of input (Ctrl-D)."""
        return await self._ask("> ")

    async def ask_fresh(self, prompt: str) -> str | None:
        """Like read_line, but ignores what was typed before the question was shown."""
        _drop_typed_ahead()
        return await self._ask(prompt)

    async def _ask(self, prompt: str) -> str | None:
        print(prompt, end="", flush=True)
        if self._pending is None:
            self._pending = asyncio.ensure_future(asyncio.to_thread(self._read_or_none))
        line = await asyncio.shield(self._pending)  # shield: cancelling the question keeps the read thread alive for next usage.
        self._pending = None
        return line

    def _read_or_none(self) -> str | None:
        try:
            return self._read()
        except EOFError:
            return None


def _drop_typed_ahead() -> None:
    """A "y" typed while the model was working must not approve a call the user has not seen."""
    if sys.platform != "win32" and sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)