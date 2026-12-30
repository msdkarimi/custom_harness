import json
from collections.abc import Awaitable, Callable
from typing import TextIO

from harness.core import (
    Allow,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalScope,
    Approver,
    Deny,
)

type Ask = Callable[[str], Awaitable[str | None]]  # prompt -> answer; None means end of input

_SCOPES = {"y": ApprovalScope.ONCE, "s": ApprovalScope.SESSION, "p": ApprovalScope.PROJECT}
_PROMPT = "Allow? [y/s/p/n] "


class CliApprover:
    """Shows a tool call in the terminal and asks the user."""

    def __init__(self, *, ask: Ask, out: TextIO, max_chars: int) -> None:
        self._ask = ask
        self._out = out
        self._max_chars = max_chars

    async def ask(self, request: ApprovalRequest) -> ApprovalDecision:
        self._write(self._question(request))
        while True:
            answer = await self._ask(_PROMPT)
            if answer is None:  # Ctrl-D: no answer is not a yes
                self._write("\n")
                return Deny(reason="the user gave no answer")
            choice, _, rest = answer.strip().partition(" ")
            choice, rest = choice.lower(), rest.strip()
            if choice == "n":
                return Deny(reason=rest)
            if choice in _SCOPES and not rest:  # "y but ..." is not a clear yes
                return Allow(scope=_SCOPES[choice])
            self._write("Please answer y, s, p or n.\n")

    def _question(self, request: ApprovalRequest) -> str:
        what = f"every `{request.tool}` call"
        if request.subject is not None:
            what += f" with `{_one_line(request.subject)}`"
        details = request.preview or json.dumps(request.arguments, indent=2, ensure_ascii=False)
        who = f" (agent {visible(request.agent)})" if request.agent else ""
        return (
            f"\n--- `{visible(request.tool)}`{who} needs your approval ---\n"
            f"{self._shorten(visible(details))}\n"
            "  y  allow once\n"
            f"  s  allow {visible(what)} for this session\n"
            f"  p  allow {visible(what)} always in this project\n"
            "  n  deny; add a reason for the model if you like: n use uv instead\n"
        )

    def _shorten(self, text: str) -> str:
        hidden = len(text) - self._max_chars
        if hidden <= 0:
            return text
        head = (self._max_chars + 1) // 2
        tail = self._max_chars - head
        return f"{text[:head]}\n[!!! {hidden} characters are NOT shown here !!!]\n{text[len(text) - tail:]}"

    def _write(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()

def _one_line(text: str, limit: int = 80) -> str:
    """For the answer list. The full text is already shown above it."""
    text = text.replace("\n", "\\n")
    return text if len(text) <= limit else text[:limit] + "..."

def visible(text: str) -> str:
    """Escape what a terminal would act on: the model must not be able to hide or rewrite part of the question."""
    return "".join(c if c.isprintable() or c == "\n" else c.encode("unicode_escape").decode("ascii") for c in text)


def _check(approver: CliApprover) -> Approver:
    return approver