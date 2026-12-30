import asyncio
from collections.abc import Callable, Collection
from contextlib import aclosing, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final
from uuid import uuid4

from harness.agents.definition import Agent
from harness.core import (
    AssistantMessageCompleted,
    EngineFailed,
    Event,
    LimitExceeded,
    SessionUsage,
    Severity,
    StopReason,
    SubagentRun,
    ToolResult,
    TurnEnded,
)
from harness.runtime import Session

type MakeSession = Callable[[Agent, str, int], Session]  # agent, session id, most model calls per turn
type OnAgentEvent = Callable[[str, Event], None]  # agent name, event: lets a client show what agents do

_WRAP_UP: Final = (
    "You have used all your steps. Do not call any more tools. Answer the task now with what you have found, "
    "and say clearly what is missing or not checked."
)


@dataclass
class _Outcome:
    text: str = ""  # subagent's last message
    stop: StopReason = StopReason.ERROR
    problem: str = ""


class AgentRunner:
    """Agents that only read run side by side. Agents that can change something run one at a time."""

    def __init__(
        self,
        make_session: MakeSession,
        *,
        max_steps: int,
        max_parallel: int,
        writers: Collection[str] = (),  # names of the agents with a tool that changes something
        on_event: OnAgentEvent | None = None,
    ) -> None:
        self._make_session = make_session
        self._max_steps = max_steps
        self._writers = frozenset(writers)
        self._on_event = on_event
        self._slots = asyncio.Semaphore(max_parallel)
        self._writing = asyncio.Lock()

    async def run(self, agent: Agent, task: str, *, parent_id: str) -> ToolResult:
        session_id = f"{parent_id}-{uuid4().hex[:8]}"  # starts like the parent's, so they are listed together
        async with self._writing if agent.name in self._writers else nullcontext(), self._slots:
            session = self._make_session(agent, session_id, agent.max_steps or self._max_steps)
            outcome = await self._turn(agent, session, task)
            if outcome.stop is StopReason.MAX_STEPS:  # one more call, so that its work is not lost
                session = self._make_session(agent, session_id, 1)
                outcome = await self._turn(agent, session, _WRAP_UP)
        usage = session.usage or SessionUsage(started_at=datetime.now(UTC))
        result = _result(agent.name, outcome)
        return result.model_copy(
            update={"subagent": SubagentRun(agent=agent.name, session_id=session_id, usage=usage)}
        )

    async def _turn(self, agent: Agent, session: Session, text: str) -> _Outcome:
        """Cancelling this cancels the agent, and waits until its turn has ended and is saved."""
        cancelled = asyncio.Event()
        work = asyncio.ensure_future(self._consume(agent, session, text, cancelled))
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            cancelled.set()
            session.cancel()
            try:
                await asyncio.wait({work})
            finally:
                work.cancel()  # only matters if we were cancelled a second time
            if not work.cancelled():
                work.exception()  # mark it as seen; the cancel wins
            raise

    async def _consume(self, agent: Agent, session: Session, text: str, cancelled: asyncio.Event) -> _Outcome:
        outcome = _Outcome()
        async with aclosing(session.submit(text)) as events:
            async for event in events:
                if cancelled.is_set():  # the cancel came before the turn had started
                    session.cancel()
                if self._on_event is not None:
                    self._on_event(agent.name, event)
                match event:
                    case AssistantMessageCompleted(message=message) if message.content:
                        outcome.text = message.content
                    case EngineFailed(error=error):
                        outcome.problem = error
                    case LimitExceeded(violation=violation) if violation.severity is Severity.STOP:
                        outcome.problem = violation.message
                    case TurnEnded(stop_reason=reason):
                        outcome.stop = reason
        return outcome


def _result(name: str, outcome: _Outcome) -> ToolResult:
    if outcome.stop is StopReason.END_TURN:
        return ToolResult(content=outcome.text)
    if outcome.stop is StopReason.MAX_TOKENS and outcome.text:
        return ToolResult(content=f"{outcome.text}\n\n[The answer was too long: its end is missing.]")
    lines = [f"The agent {name!r} did not finish the task ({outcome.problem or outcome.stop.value})."]
    if outcome.text:
        lines.append(f"Its last message was:\n{outcome.text}\n")
    lines.append("Do the task yourself, or give the agent a smaller one.")
    return ToolResult(content="\n".join(lines), is_error=True)
