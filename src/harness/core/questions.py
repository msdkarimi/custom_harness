from collections.abc import Sequence
from typing import Protocol

from pydantic import Field

from harness.core.model import HarnessModel


class QuestionOption(HarnessModel):
    """possible option for given question."""

    label: str = Field(min_length=1, description="The choice, in a few words")
    description: str = Field(default="", description="What picking it means, in one sentence")


class Question(HarnessModel):
    """One multiple-choice question. The user can always answer in her/his own words instead."""

    question: str = Field(min_length=1, description="The full question, ending with ?")
    options: list[QuestionOption] = Field(min_length=2, description="The choices; put your recommendation first")
    multi_select: bool = Field(default=False, description="True if the user may pick more than one")


class Answer(HarnessModel):
    """The user's answer to one question."""

    question: str
    choices: tuple[str, ...] = ()  # labels of the picked options
    own_words: str = ""  # what the user typed instead of picking


class Answered(HarnessModel):
    answers: tuple[Answer, ...]


class Dismissed(HarnessModel):
    reason: str = ""  # e.g. "the user skipped the questions"


type QuestionOutcome = Answered | Dismissed


class Asker(Protocol):
    """Port: questions for the human. Each client (terminal, web, IDE) has its own implementation."""

    async def ask(self, questions: Sequence[Question]) -> QuestionOutcome: ...
