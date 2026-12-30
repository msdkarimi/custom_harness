from typing import TextIO

from harness.core import Event, ToolCallEnded, ToolCallStarted


class AgentProgress:
    """Shows in the terminal what the agents are doing, one line per tool call."""

    def __init__(self, out: TextIO) -> None:
        self._out = out

    def show(self, agent: str, event: Event) -> None:
        match event:
            case ToolCallStarted(call=call):
                self._write(f"  [{agent} 🛠️{call.name} {str(call.arguments)[:150]}]\n")
            case ToolCallEnded(call=call, result=result) if result.is_error:
                self._write(f"  [{agent} ⚠️{call.name} failed: {result.content[:150]!r}]\n")
            case _:
                pass  # its answer goes to the main agent; the main agent tells the user

    def _write(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()