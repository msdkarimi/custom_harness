import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing
from datetime import UTC, datetime

from harness.core import (
    AssistantMessageCompleted,
    ConversationStore,
    Engine,
    Event,
    EventLog,
    EventSink,
    HarnessError,
    HistoryCompacted,
    HistoryPruner,
    HistoryRewritten,
    LimitExceeded,
    LimitViolation,
    MaxInputCharsError,
    Message,
    NoPruner,
    Role,
    SessionLimit,
    SessionMeta,
    SessionMetaStore,
    SessionOwnershipError,
    SessionUsage,
    StopReason,
    ToolCallEnded,
    ToolSpec,
    TurnContext,
    TurnEnded,
    UsageReported,
    UserMessageAdded,
    estimate_context_tokens,
    tool_result_message,
)
from harness.runtime.limits import Prices, check, count
from harness.runtime.repair import repair_tool_history

logger = logging.getLogger(__name__)

def _default_turn_id()->str:
    return str(uuid.uuid4())

def _now() -> datetime:
    return datetime.now(UTC)

class Session:
    def __init__(
        self,
        session_id: str,
        *,
        user_id: str,
        engine: Engine,
        store: ConversationStore,
        sink: EventSink,
        tools: Sequence[ToolSpec] = (),
        system_prompt: str = "",
        max_steps: int = 50,
        new_turn_id: Callable[[], str] = _default_turn_id,   # default: a uuid-based id
        max_input_chars:int|None = None,
        pruner: HistoryPruner | None = None,
        chars_per_token: int = 4,
        event_log: EventLog | None = None,
        meta_store: SessionMetaStore | None = None,
        limits: Sequence[SessionLimit] = (),
        prices: Prices | None = None,
        clock: Callable[[], datetime] = _now,
    ) -> None:

        self._pruner = pruner or NoPruner()

        if self._pruner.rewrites_history and event_log is None:
            raise ValueError("a history pruner needs an event log: it keeps the tool results the pruner clears")

        self._user_id = user_id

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
        self._cpt = chars_per_token
        self._event_log = event_log
        self._meta_store = meta_store
        self._meta = SessionMeta()
        self._limits = tuple(limits)
        self._prices = prices
        self._clock = clock


    async def _load_meta(self) -> SessionMeta:
        meta = self._meta
        if self._meta_store is not None:
            meta = await self._meta_store.load(self._session_id)
        if meta.user_id not in (None, self._user_id):
            raise SessionOwnershipError(f"session {self._session_id} belongs to another user")
        self._meta = meta
        return meta

    async def _save_meta(self, meta: SessionMeta) -> None:
        self._meta = meta
        if self._meta_store is not None:
            await self._meta_store.save(self._session_id, meta)


    async def _append_store(self, event: Event) -> bool:
        """if event type is relevant to context it should return True."""
        match event:
            case AssistantMessageCompleted(message=m):
                await self._store.append(self._session_id, m)
            case ToolCallEnded(call=c, result=r):
                tool_msg = tool_result_message(call=c, result=r)
                await self._store.append(self._session_id, tool_msg)
            case _:
                return False

        return True

    async def _save_compacted(self, event: HistoryCompacted) -> int:
        """Replace the oldest stored messages by the summary. Returns the new history length."""
        stored = await self._store.load(self._session_id)
        if len(stored) < event.compaction.removed:
            raise HarnessError(
                f"Inconsistent compaction; session {self._session_id}: the store has {len(stored)} messages, "
                f"but the summary replaces {event.compaction.removed}"
            )
        shorter = event.compaction.apply(stored)
        await self._store.replace(self._session_id, shorter)
        # Counts only: never log history content.
        logger.info("Session %s: %d messages summarized, %d left", self._session_id, event.compaction.removed, len(shorter))
        return len(shorter)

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
            # handling unbounded error in finally block if something breaks before/during reading the session meta

            meta: SessionMeta | None = None
            completed = False



            try:
                # handling session metadata
                meta = await self._load_meta()

                turn_id = self._new_turn_id()

                # handling limitations
                usage = meta.usage or SessionUsage(started_at=self._clock())
                stop, _ = check(self._limits, usage, self._clock(), meta.limits_warned)
                if stop is not None:
                    # Nothing is stored and the model is not called: the next turn would only spend more.
                    for refused in (LimitExceeded(violation=stop), TurnEnded(stop_reason=StopReason.LIMIT)):
                        refused = self._stamp(refused, turn_id)
                        await self._log(refused)
                        await self._emit(refused)
                        yield refused
                    return
                usage = usage.model_copy(update={"turns": usage.turns + 1})
                meta = meta.model_copy(update={"usage": usage})

                user_message = Message(role=Role.USER, content=text)
                user_msg_added = UserMessageAdded(
                    user_id=self._user_id,
                    session_id=self._session_id,
                    turn_id=turn_id,
                    message=user_message)

                await self._log(user_msg_added) # record
                await self._store.append(self._session_id, user_message) # store
                await self._emit(user_msg_added) # notify


                frozen = meta.system_prompt if meta.system_prompt is not None else self._system_prompt

                if frozen != self._system_prompt:
                    logger.info("Session %s keeps its saved system prompt", self._session_id)

                meta = meta.model_copy(update={
                    "user_id": self._user_id,
                    "prompt_index": meta.prompt_index + 1,
                    "system_prompt": frozen,})
                await self._save_meta(meta)

                # load history
                messages = await self._store.load(self._session_id)
                # handle missing results for given tool call(s)
                repair = repair_tool_history(messages)

                # a repair shifts indexes, so the saved estimate no longer applies
                estimate = None if repair.changed else estimate_context_tokens(
                    repair.messages, reported=meta.context_tokens, mark=meta.context_mark, chars_per_token=self._cpt,
                )

                # here prune the history of messages if prune policy is met.
                pruned, cleared = self._pruner.retain(
                    repair.messages, human_prompts=meta.prompt_index, context_tokens=estimate,
                )
                # if any message has got cleared/changed we need to
                if repair.changed or cleared:
                    # after a rewrite, the old token count and index describe a different history.
                    meta = meta.model_copy(update={"context_tokens": None, "context_mark": 0})
                    # Counts only: never log history content.
                    level = logging.WARNING if repair.changed else logging.INFO

                    logger.log(level,
                        "Rewrote session %s history: inserted=%d duplicates_removed=%d stripped=%d cleared=%d",
                        self._session_id,
                        repair.inserted,
                        repair.duplicates_removed,
                        len(repair.stripped_ids),
                        cleared,
                    )

                    rewritten = HistoryRewritten(
                        session_id=self._session_id, turn_id=turn_id,
                        user_id=self._user_id,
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
                    user_id=self._user_id,
                    turn_id=turn_id,
                    system_prompt=frozen,
                    messages=messages,
                    tools=self._tools,
                    max_steps=self._max_steps,
                    context_tokens= estimate_context_tokens(
                        messages,reported=meta.context_tokens,
                        mark=meta.context_mark, chars_per_token=self._cpt),
                    cancel=cancel,
                )

                history_len = len(messages)
                pending: int | None = None

                stopped_by: LimitViolation | None = None  # the limit that ended this turn

                # since the yield suspends the lock in submit aclose of caller can free the lock.
                async with aclosing(self._engine.run_turn(ctx)) as events:
                    async for event in events:
                        if isinstance(event, UsageReported) and event.input_tokens:
                            pending = event.input_tokens + event.output_tokens

                        await self._log(event) # record. this is super set of store

                        if isinstance(event, HistoryCompacted):
                            # The engine works on the shorter history from now on, so the store must have it too.
                            history_len = await self._save_compacted(event)
                            # the old size and index describe the history before the summary, so we erase them.
                            meta = meta.model_copy(update={"context_tokens": None, "context_mark": 0})
                            pending = None

                        # if event is relevant, and message is stored correctly then we need to increment the mark, and update the session's meta
                        if await self._append_store(event): # store. this is for model, what model sees next time
                            history_len += 1
                            if isinstance(event, AssistantMessageCompleted) and pending is not None:
                                meta = meta.model_copy(update={
                                    "context_mark": history_len,
                                    "context_tokens": pending,
                                })
                                pending = None

                        # await self._emit(event) # notify. this is for monitoring/telemetry
                        # yield event # this is for caller

                        if isinstance(event, TurnEnded) and stopped_by is not None:
                            event = event.model_copy(update={"stop_reason": StopReason.LIMIT})

                        await self._emit(event) # notify. this is for monitoring/telemetry
                        yield event # this is for caller

                        # when turn is going to be over, we also check it limits.
                        counted = count(usage, event, self._prices)
                        if counted is not None:
                            usage = counted
                            meta = meta.model_copy(update={"usage": usage})
                            stop, warnings = check(self._limits, usage, self._clock(), meta.limits_warned)
                            notices = list(warnings)
                            if stop is not None and stopped_by is None:  # say it once, then stop
                                stopped_by = stop
                                notices.append(stop)
                                cancel.set()  # the engine ends the turn after this event; kind of graceful termination
                            for violation in notices:
                                notice = self._stamp(LimitExceeded(violation=violation), turn_id)
                                await self._log(notice) # record it
                                await self._emit(notice) # send to telemetry
                                yield notice # deliver to caller.
                            if warnings:
                                # update warnings of metadata
                                warned = (*meta.limits_warned, *(w.limit for w in warnings))
                                meta = meta.model_copy(update={"limits_warned": warned})


                completed = True

            finally:
                self._cancel = None # clean up stale event for ended turn.
                if meta is not None:
                    if completed:
                        await self._save_meta(meta) # outload error propagation
                    else:
                        try:
                            await self._save_meta(meta) # preserve even if engine crashes or cancel is requested.
                        except Exception:
                            logger.warning("Could not save meta for session %s", self._session_id, exc_info=True)


    def _stamp[E: Event](self, event: E, turn_id: str) -> E:
        """Session-level events carry the ids but no seq, like UserMessageAdded."""
        return event.model_copy(update={"session_id": self._session_id, "user_id": self._user_id, "turn_id": turn_id})

    def cancel(self) -> None:
        """Ask the running turn to stop; it ends with CANCELLED. No-op when idle."""
        if self._cancel is not None:
            self._cancel.set()
        else:
            logger.debug("Cancelling Idle session %s has no effect!", self._session_id)

    @property
    def usage(self) -> SessionUsage | None:
        """What the session used so far, its subagents included. None before its first turn."""
        return self._meta.usage

    def if_session_lock_is_acquired(self) -> bool:
        return self._lock.locked()

    async def history(self)->tuple[Message, ...]:
        await self._load_meta()  # checks the ownership
        return await self._store.load(self._session_id)




