import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing

from harness.core import (
    AssistantMessageCompleted,
    ConversationStore,
    Engine,
    Event,
    EventSink,
    MaxInputCharsError,
    Message,
    Role,
    ToolCallEnded,
    ToolSpec,
    TurnContext,
)
from harness.runtime.repair import repair_tool_history

logger = logging.getLogger(__name__)

def _default_turn_id()->str:
    return str(uuid.uuid4())

class Session:
    def __init__(
        self,
        session_id: str,
        *,
        engine: Engine,
        store: ConversationStore,
        sink: EventSink,
        tools: Sequence[ToolSpec] = (),
        system_prompt: str = "",
        max_steps: int = 50,
        new_turn_id: Callable[[], str] = _default_turn_id,   # default: a uuid-based id
        max_input_chars:int|None = None,
    ) -> None:
        self._session_id = session_id
        self._engine = engine
        self._store = store
        self._sink = sink
        self._tools = tuple(tools)
        self._system_prompt = system_prompt
        self._max_steps = max_steps
        self._new_turn_id = new_turn_id

        self._lock = asyncio.Lock()
        self._cancel: asyncio.Event | None = None

        if max_input_chars is not None and max_input_chars < 1:
            raise ValueError("max_input_chars must be >= 1 or None")
        self._max_input_chars = max_input_chars


    async def _record(self, event: Event) -> None:
        match event:
            case AssistantMessageCompleted(message=m):
                await self._store.append(self._session_id, m)
            case ToolCallEnded(call=c, result=r):
                m = Message(role=Role.TOOL, content=r.content, tool_call_id=c.id, is_error=r.is_error)
                await self._store.append(self._session_id, m)
            case _:
                pass


    async def _emit(self, event:Event)-> None:
        try:
            await self._sink.emit(event)
        except Exception:
            # We `DON'T` log the event itself, because it may contain user content.
            logger.warning("Event sink failed for %s", type(event).__name__, exc_info=True)

    async def submit(self, text: str) -> AsyncGenerator[Event]:
        """Run one turn for ``text`` and stream its events.

        This is an async generator. Consume it to the end, or wrap it in
        ``contextlib.aclosing`` if you may stop early; an unclosed stream keeps
        the session locked. Use ``cancel()`` to stop the turn itself.

        Raises ValueError on the first iteration if ``text`` is blank.

        - Reason for not catching exceptions for store:
        If Session caught the store error and continued, the user would see a reply that was never saved.
        On the next turn or after a restart, it would be gone, and the model would answer as if it had never happened.
        Silently losing data is the worst outcome. A loud failure is better.

        """
        if not text.strip():
            raise ValueError("Provided input is empty")

        if self._max_input_chars and len(text) > self._max_input_chars:
            raise MaxInputCharsError(
                f"input is {len(text)} characters; the limit is {self._max_input_chars}")

        # one turn a time
        async with self._lock:
            # cancelable from the beginning
            cancel = asyncio.Event()
            self._cancel = cancel
            try:

                # preserve user message
                await self._store.append(self._session_id, Message(role=Role.USER, content=text))
                # load history
                messages = await self._store.load(self._session_id)
                # handle missing results for given tool call(s)
                repair = repair_tool_history(messages)
                if repair.changed:
                    await self._store.replace(self._session_id, repair.messages)
                    # Counts only: never log history content.
                    logger.warning(
                        "Repaired session %s history: inserted=%d duplicates_removed=%d stripped=%d",
                        self._session_id,
                        repair.inserted,
                        repair.duplicates_removed,
                        len(repair.stripped_ids),
                    )
                    messages = repair.messages


                ctx = TurnContext(
                    session_id=self._session_id,
                    turn_id=self._new_turn_id(),
                    system_prompt=self._system_prompt,
                    messages=messages,
                    tools=self._tools,
                    max_steps=self._max_steps,
                    cancel=cancel,
                )
                # since the yield suspends the lock in submit aclose of caller can free the lock.
                async with aclosing(self._engine.run_turn(ctx)) as events:
                    async for event in events:
                        await self._record(event) # this is for model, what model sees next time
                        await self._emit(event) # this is for monitoring/telemetry
                        yield event # this is for caller
            finally:
                self._cancel = None # clean up stale event for ended turn.

    def cancel(self) -> None:
        """Ask the running turn to stop; it ends with CANCELLED. No-op when idle."""
        if self._cancel is not None:
            self._cancel.set()
        else:
            logger.debug("Cancelling Idle session %s has no effect!", self._session_id)

    def if_session_lock_is_acquired(self) -> bool:
        return self._lock.locked()

    async def history(self)->tuple[Message, ...]:
        return await self._store.load(self._session_id)




