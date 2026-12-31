import asyncio
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Final

if sys.platform == "win32":
    import msvcrt
else:
     import termios

# Bracketed paste: the terminal marks the start and the end of pasted text, so its line breaks do not send it.
_PASTE_ON: Final = "\x1b[?2004h"
_PASTE_OFF: Final = "\x1b[?2004l"
_PASTE_START: Final = "\x1b[200~"
_PASTE_END: Final = "\x1b[201~"
BLOCK: Final = '"""'  # where the terminal cannot mark pastes: a line with only """ starts and ends a message


class Terminal:
    """The only reader of stdin. The chat prompt and the approval question share it.

    A thread blocked in input() cannot be stopped. When Ctrl-C cancels a question, its read stays open,
    and the next question takes it over; a second thread would compete for the same line.
    """

    def __init__(self, read: Callable[[], str] = input) -> None:
        self._read = read
        self._pending: asyncio.Future[str | None] | None = None
        self._ctrl_c_at = float("-inf")

    async def read_line(self) -> str | None:
        """The next chat message, or None at the end of input (Ctrl-D). A message can have several lines."""
        return await self._ask("> ")

    async def ask_fresh(self, prompt: str) -> str | None:
        """Like read_line, but ignores what was typed before the question was shown."""
        _drop_typed_ahead()
        return await self._ask(prompt)

    def note_ctrl_c(self) -> None:
        """Call it for every Ctrl-C, see _ended_by_ctrl_c."""
        self._ctrl_c_at = time.monotonic()

    @contextmanager
    def pasting(self) -> Iterator[None]:
        """Ask the terminal to mark pasted text while the chat runs, and stop that afterwards."""
        if sys.platform == "win32" or not (sys.stdin.isatty() and sys.stdout.isatty()):
            yield
        else:
            saved = termios.tcgetattr(sys.stdin)
            quiet = termios.tcgetattr(sys.stdin)
            quiet[
                3] &= ~termios.ECHOCTL  # echo the marks as they are, so the terminal hides them instead of showing ^[[200~
            termios.tcsetattr(sys.stdin, termios.TCSANOW, quiet)
            print(_PASTE_ON, end="", flush=True)
            try:
                yield
            finally:
                print(_PASTE_OFF, end="", flush=True)
                termios.tcsetattr(sys.stdin, termios.TCSANOW, saved)

    async def _ask(self, prompt: str) -> str | None:
        print(prompt, end="", flush=True)
        if self._pending is None:
            self._pending = asyncio.ensure_future(asyncio.to_thread(self._read_message))
        line = await asyncio.shield(self._pending)  # shield: cancelling the question keeps the read thread alive for next usage.
        self._pending = None
        return line

    def _read_message(self) -> str | None:
        """One line, or several: a paste, or a block between two lines of \"\"\"."""
        first = self._read_or_none()
        if first is None:
            return None
        if _PASTE_START in first:
            lines = self._read_until(first, lambda line: _PASTE_END in line)
            return "\n".join(lines).replace(_PASTE_START, "").replace(_PASTE_END, "")
        if first.strip() == BLOCK:
            lines = self._read_until(None, lambda line: line.strip() == BLOCK)
            if lines and lines[-1].strip() == BLOCK:
                lines.pop()  # the closing """, if the input did not end before it
            return "\n".join(lines)
        return first

    def _read_until(self, first: str | None, is_last: Callable[[str], bool]) -> list[str]:
        """Read lines until ``is_last`` says so, or until the input ends. Includes the last line."""
        lines = [] if first is None else [first]
        while not lines or not is_last(lines[-1]):
            line = self._read_or_none()
            if line is None:  # Ctrl-D in the middle: keep what was entered
                break
            lines.append(line)
        return lines

    def _read_or_none(self) -> str | None:
        while True:
            try:
                return self._read()
            except EOFError:
                if not self._ended_by_ctrl_c():
                    return None

    def _ended_by_ctrl_c(self) -> bool:
        """On Windows, Ctrl-C ends an open input() as if the input were over. That must not close the chat."""
        if sys.platform != "win32":
            return False
        time.sleep(0.3)  # the note comes from another thread and can be a little later
        return time.monotonic() - self._ctrl_c_at < 1.0

def _drop_typed_ahead() -> None:
    """A "y" typed while the model was working must not approve a call the user has not seen."""
    if not sys.stdin.isatty():
        return
    if sys.platform == "win32":
        while msvcrt.kbhit():
            msvcrt.getwch()
    else:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)