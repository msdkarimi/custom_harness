import asyncio
import re
from collections.abc import Sequence
from typing import Final, TextIO

from harness.clients.approval import Ask, visible
from harness.core import Answer, Answered, Asker, Dismissed, Question, QuestionOutcome

SKIP: Final = "/skip"


class CliAsker:
    """Shows the agent's questions in the terminal, one at a time.

    The user answers with a number, several numbers for a multi-select question (``1 3``),
    or in their own words. ``/skip`` or Ctrl-D skips all questions.
    """

    def __init__(self, *, ask: Ask, out: TextIO) -> None:
        self._ask = ask
        self._out = out

    async def ask(self, questions: Sequence[Question]) -> QuestionOutcome:
        answers: list[Answer] = []
        try:
            for number, question in enumerate(questions, 1):
                self._write(self._show(question, number, len(questions)))
                answer = await self._answer(question)
                if answer is None:
                    return Dismissed(reason="the user skipped the questions")
                answers.append(answer)
        except asyncio.CancelledError:  # Ctrl-C or the time ran out
            self._write("\n[question closed]\n")
            raise
        return Answered(answers=tuple(answers))

    async def _answer(self, question: Question) -> Answer | None:
        count = len(question.options)
        prompt = f"Answer [1-{count}{' ...' if question.multi_select else ''}]: "
        while True:
            text = await self._ask(prompt)
            if text is None or text.strip() == SKIP:
                return None
            text = text.strip()
            if not text:
                self._write("Please pick a number, or type your answer.\n")
                continue
            picked = _numbers(text)
            if picked is None:  # not numbers: the user's own words
                return Answer(question=question.question, own_words=text)
            if any(not 1 <= n <= count for n in picked):
                self._write(f"Please pick numbers from 1 to {count}.\n")
            elif len(picked) > 1 and not question.multi_select:
                self._write("Please pick one number.\n")
            else:
                labels = tuple(question.options[n - 1].label for n in dict.fromkeys(picked))
                return Answer(question=question.question, choices=labels)

    def _show(self, question: Question, number: int, total: int) -> str:
        lines = [f"\n--- The agent asks ({number}/{total}) ---", visible(question.question)]
        for index, option in enumerate(question.options, 1):
            about = f" - {visible(option.description)}" if option.description else ""
            lines.append(f"  {index}  {visible(option.label)}{about}")
        pick = "one or more numbers, like 1 3" if question.multi_select else "a number"
        lines.append(f"  Type {pick}, or your own answer. {SKIP} skips all questions.")
        return "\n".join(lines) + "\n"

    def _write(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()


def _numbers(text: str) -> list[int] | None:
    parts = [part for part in re.split(r"[\s,]+", text) if part]
    if not parts or not all(part.isdigit() for part in parts):
        return None
    return [int(part) for part in parts]


def _check(asker: CliAsker) -> Asker:
    return asker
