from collections.abc import Awaitable, Callable
from contextlib import aclosing
from typing import TextIO

from harness.core import (
    EngineFailed,
    Event,
    HarnessError,
    HistoryCompacted,
    LimitExceeded,
    NoticeEmitted,
    StopReason,
    TextDelta,
    ToolCallEnded,
    ToolCallStarted,
    TurnEnded,
)
from harness.runtime import Session
from harness.tools import ASK_USER_TOOL, TODO_TOOL

EXIT_COMMAND = "/exit"
QUIT_HINT = "(Ctrl-D or /exit to quit)"
_QUIET_TOOLS = (ASK_USER_TOOL, TODO_TOOL)

type ReadLine = Callable[[], Awaitable[str | None]]  # None means end of input (Ctrl-D)


class Repl:
    """Read–Eval–Print Loop over one Session.

    Input and output are injected so the loop can be tested without a terminal.
    ``on_interrupt`` is meant to be registered as the SIGINT handler: it cancels
    the running turn, or prints a hint when idle.
    """

    def __init__(self, session: Session, *, read_line: ReadLine, out: TextIO) -> None:
        self._session = session
        self._read_line = read_line
        self._out = out
        self._turn_running = False
        self._mid_line = False  # True when the last write did not end with a newline

    async def run(self) -> None:
        """Run turns until end of input or ``/exit``."""
        while True:
            line = await self._read_line()
            if line is None:  # Ctrl-D
                self._end_line()
                return
            text = line.strip()
            if text == EXIT_COMMAND:
                return
            if not text:
                continue
            await self._run_turn(line)

    def on_interrupt(self) -> None:
        """Ctrl-C: cancel the running turn; when idle, explain how to quit."""
        if self._turn_running:
            self._session.cancel()
        else:
            self._write(f"\n{QUIT_HINT}\n> ")

    async def _run_turn(self, text: str) -> None:
        self._turn_running = True
        try:
            async with aclosing(self._session.submit(text)) as events:
                async for event in events:
                    self._show(event)
        except (HarnessError, OSError) as exc:
            # The turn failed (e.g. the store could not save, or the input is too long).
            # Report it and keep the REPL running; the session is still usable.
            self._end_line()
            self._write(f"[failed: {exc}]\n")
        finally:
            self._turn_running = False

    def _show(self, event: Event) -> None:
        match event:

            case ToolCallStarted(call=call) if call.name in _QUIET_TOOLS:
                pass  # ask_user shows its questions, todo_write its list when it ends
            case ToolCallEnded(call=call, result=result) if call.name == TODO_TOOL and not result.is_error:
                self._end_line()
                self._write(f"{result.content}\n")
            case TextDelta(text=text):
                self._write(text)
            case ToolCallEnded(result=result) if result.subagent is not None:
                run = result.subagent
                self._end_line()
                self._write(
                    f"[🤖{run.agent} {'failed' if result.is_error else 'done'}: {run.usage.steps} steps, "
                    f"{run.usage.input_tokens + run.usage.output_tokens:,} tokens, ${run.usage.cost_usd:.4f}]\n"
                )
                if result.is_error:
                    self._write(f"[⚠️{result.content[:200]!r}]\n")
            case EngineFailed(error=error):
                self._end_line()
                self._write(f"[❌error: {error}]\n")
            case LimitExceeded(violation=violation):
                self._end_line()
                self._write(f"[limit: {violation.message}]\n")
            case TurnEnded(stop_reason=StopReason.END_TURN | StopReason.ERROR | StopReason.LIMIT):
                self._end_line()  # ERROR was shown by EngineFailed, LIMIT by LimitExceeded
            case TurnEnded(stop_reason=reason):
                self._end_line()
                self._write(f"[{reason}]\n")  # cancelled
            case NoticeEmitted(text=text):
                self._end_line()
                self._write(f"[{text}]\n")
            case ToolCallStarted(call=call):
                self._end_line()
                self._write(f"[🛠️{call.name} {str(call.arguments)[:200]}]\n")
            case ToolCallEnded(call=call, result=result) if result.is_error:
                self._end_line()
                self._write(f"[⚠️{call.name} failed: {result.content[:200]!r}]\n")
            case HistoryCompacted(compaction=c):
                self._end_line()
                self._write(f"[🗜️summarized {c.removed} older messages]\n")

            case _:
                pass  # TurnStarted, tool events, usage: not shown in this simple client

    def _write(self, text: str) -> None:
        if not text:
            return
        self._out.write(text)
        self._out.flush()  # deltas must appear immediately, not when the buffer fills
        self._mid_line = not text.endswith("\n")

    def _end_line(self) -> None:
        if self._mid_line:
            self._write("\n")