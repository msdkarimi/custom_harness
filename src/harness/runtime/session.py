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
    tool_result_message,
    NO_PRUNING,
    PruningPolicy,
    UserMessageAdded,
    prune_retained,
    HistoryRewritten,
    UsageReported,
    EventLog,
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
        pruning: PruningPolicy = NO_PRUNING,
        event_log: EventLog | None = None,
    ) -> None:

        if pruning.enabled and event_log is None:
            raise ValueError(
                "retained pruning needs an event log. event log keeps the tool results that pruning clears"
            )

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

        self._pruning = pruning
        self._event_log = event_log
        self._context_tokens: int | None = None


    async def _append_store(self, event: Event) -> None:
        match event:
            case AssistantMessageCompleted(message=m):
                await self._store.append(self._session_id, m)
            case ToolCallEnded(call=c, result=r):
                tool_msg = tool_result_message(call=c, result=r)
                await self._store.append(self._session_id, tool_msg)
            case _:
                pass


    async def _log(self, event: Event) -> None:
        """Records all events(most important thing in life!), a failure here must stop the turn."""
        if self._event_log is not None:
            await self._event_log.append(event)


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
                turn_id = self._new_turn_id()
                user_message = Message(role=Role.USER, content=text)
                user_msg_added = UserMessageAdded(
                    session_id=self._session_id,
                    turn_id=turn_id,
                    message=user_message)

                await self._log(user_msg_added) # record
                await self._store.append(self._session_id, user_message) # store
                await self._emit(user_msg_added) # notify

                # load history
                messages = await self._store.load(self._session_id)
                # handle missing results for given tool call(s)
                repair = repair_tool_history(messages)
                # here prune the
                pruned, cleared = prune_retained(repair.messages, self._pruning)
                # if any message has got cleared/changed we need to
                if repair.changed or cleared:
                    # Counts only: never log history content.
                    logger.warning(
                        "Repaired session %s history: inserted=%d duplicates_removed=%d stripped=%d, cleared=%d",
                        self._session_id,
                        repair.inserted,
                        repair.duplicates_removed,
                        len(repair.stripped_ids),
                        cleared,
                    )

                    rewritten = HistoryRewritten(
                        session_id=self._session_id, turn_id=turn_id,
                        repaired_inserted=repair.inserted,
                        duplicates_removed=repair.duplicates_removed,
                        orphans_stripped=len(repair.stripped_ids),
                        tool_results_cleared=cleared,
                    )

                    await self._log(rewritten) # record
                    await self._store.replace(self._session_id, pruned) # store
                    await self._emit(rewritten) # notify

                messages = pruned

                ctx = TurnContext(
                    session_id=self._session_id,
                    turn_id=turn_id,
                    system_prompt=self._system_prompt,
                    messages=messages,
                    tools=self._tools,
                    max_steps=self._max_steps,
                    context_tokens=self._context_tokens,
                    cancel=cancel,
                )
                # since the yield suspends the lock in submit aclose of caller can free the lock.
                async with aclosing(self._engine.run_turn(ctx)) as events:
                    async for event in events:

                        if isinstance(event, UsageReported) and event.input_tokens:
                            self._context_tokens = event.input_tokens + event.output_tokens

                        await self._log(event) # record. this is super set of store
                        await self._append_store(event) # store. this is for model, what model sees next time
                        await self._emit(event) # notify. this is for monitoring/telemetry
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




