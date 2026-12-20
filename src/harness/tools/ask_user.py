import asyncio
from typing import Final

from pydantic import Field

from harness.core import (
    Answered,
    Asker,
    HarnessError,
    HarnessModel,
    Question,
    ToolCallContext,
    ToolResult,
    ToolSpec,
    define_tool,
)

ASK_USER_TOOL: Final = "ask_user"

_DESCRIPTION: Final = """Ask the user one or more multiple-choice questions and wait for the answers.
Use it only when you cannot go on well without the user's choice: the request can mean very different \
things, or there are real options with different results. Do not ask what you can find out yourself \
by reading files, and do not ask for permission to use a tool: tools ask the user themselves.
- At most {max_questions} questions per call, each with 2 to {max_options} options.
- Put your recommendation first and add " (recommended)" to its label.
- The user can also answer in their own words.
- If the user does not answer, go on with your best judgment and say what you assumed."""


class AskUserArgs(HarnessModel):
    questions: list[Question] = Field(min_length=1, description="The questions, asked in this order")


class AskUserLimits(HarnessModel):
    max_questions: int = Field(ge=1)
    max_options: int = Field(ge=2)
    timeout_secs: float | None = Field(default=None, gt=0)  # None: wait as long as it takes


def ask_user_tool(asker: Asker, limits: AskUserLimits) -> ToolSpec:
    async def handler(args: AskUserArgs, ctx: ToolCallContext) -> ToolResult:
        _check(args.questions, limits)
        try:
            async with asyncio.timeout(limits.timeout_secs):
                outcome = await asker.ask(args.questions)
        except TimeoutError:
            return ToolResult(content=(
                f"The user did not answer within {_duration(limits.timeout_secs or 0)}. "
                "Go on with your best judgment and say what you assumed."
            ))
        if isinstance(outcome, Answered):
            return ToolResult(content=format_answers(outcome))
        why = f" ({outcome.reason})" if outcome.reason else ""
        return ToolResult(content=(
            f"The user did not answer{why}. Do not ask the same again. "
            "Go on with your best judgment and say what you assumed, or stop and say what you need."
        ))

    return define_tool(
        name=ASK_USER_TOOL,
        description=_DESCRIPTION.format(max_questions=limits.max_questions, max_options=limits.max_options),
        args=AskUserArgs,
        handler=handler,
        read_only=True,  # it only asks; the user is the one who decides
    )


def format_answers(outcome: Answered) -> str:
    lines = ["The user answered:"]
    for answer in outcome.answers:
        lines.append(f"- {answer.question}")
        if answer.choices:
            lines.append(f"  -> {', '.join(answer.choices)}")
        if answer.own_words:
            lines.append(f"  -> in their own words: {answer.own_words}")
    return "\n".join(lines)


def _duration(secs: float) -> str:
    return f"{secs:g} seconds" if secs < 120 else f"{round(secs / 60)} minutes"


def _check(questions: list[Question], limits: AskUserLimits) -> None:
    if len(questions) > limits.max_questions:
        raise HarnessError(f"{len(questions)} questions; ask at most {limits.max_questions} at once.")
    for number, question in enumerate(questions, 1):
        if len(question.options) > limits.max_options:
            raise HarnessError(
                f"question {number} has {len(question.options)} options; give at most {limits.max_options}."
            )
        labels = [option.label.strip().lower() for option in question.options]
        if len(set(labels)) != len(labels):
            raise HarnessError(f"question {number} has two options with the same label.")
