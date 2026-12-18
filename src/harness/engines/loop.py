from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Final

from harness.core import (
    AssistantMessageCompleted,
    CompactionError,
    Compactor,
    ContextEdited,
    EmptyResponseError,
    Event,
    Heartbeat,
    HistoryCompacted,
    Message,
    ModelCallStarted,
    ModelProvider,
    ModelRequest,
    NoProjection,
    NoticeEmitted,
    ProviderContractError,
    ProviderError,
    ProviderErrorKind,
    ProviderFinished,
    ProviderRetrying,
    ProviderStopReason,
    RequestProjector,
    Role,
    StopReason,
    TextChunk,
    TextDelta,
    ToolCallEnded,
    ToolCallReady,
    ToolCallStarted,
    TurnContext,
    TurnEnded,
    UsageReported,
    estimate_context_tokens,
    tool_result_message,
    tool_schemas,
)
from harness.engines.base import BaseEngine
from harness.engines.steps import (
    CANCELLED,
    cancellable_stream,
    plan_batches,
    run_batch,
    wait_or_cancel,
)

# How a response WITHOUT tool calls ends the turn.
_TURN_STOP: Final = {
    ProviderStopReason.END_TURN: StopReason.END_TURN,
    ProviderStopReason.MAX_TOKENS: StopReason.MAX_TOKENS,
    ProviderStopReason.REFUSAL: StopReason.REFUSAL,
}


@dataclass
class _Compacted:
    """What one compaction attempt did. ``messages`` is set when the history is shorter now."""

    messages: list[Message] | None = None
    cancelled: bool = False
    failed: bool = False  # the summary did not work; a warning was shown


class LoopEngine(BaseEngine):
    """Model → tools → model, until the model stops calling tools.

    - Never writes to the store: Session records AssistantMessageCompleted / ToolCallEnded.
    - Tools run in batches: consecutive concurrency-safe calls together, others alone.
    - Cancel interrupts a silent stream or a running tool; dangling calls are
      repaired at the next turn start.
    - ProviderError propagates; BaseEngine turns it into EngineFailed + ERROR.
    - With a compactor, older messages are summarized before a call that would be too long, and once per turn
      after the provider refused a call as too long. A summary that fails is not tried again in the same turn.
    """

    name = "loop"

    def __init__(self, provider: ModelProvider,
                 *,
                 model: str,
                 projector : RequestProjector | None = None ,
                 chars_per_token: int = 4,
                 max_tokens: int = 4096,
                 compactor: Compactor | None = None) -> None:
        if not model:
            raise ValueError("model must not be empty")
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self._provider = provider
        self._model = model
        self._projector = projector or NoProjection()
        self._max_tokens = max_tokens
        self._cpt = chars_per_token
        self._compactor = compactor

    async def _run(self, ctx: TurnContext) -> AsyncGenerator[Event]:
        messages = list(ctx.messages)
        schemas = tool_schemas(ctx.tools)
        reported = ctx.context_tokens

        mark = len(messages)
        pending: int | None = None
        summary_failed = False  # a failed summary is not tried again in this turn: it would fail the same way
        forced = False  # after the provider refused a call as too long: once per turn, so it can never loop

        for _ in range(ctx.max_steps):

            context_tokens = estimate_context_tokens(
                tuple(messages), reported=reported, mark=mark,
                chars_per_token=self._cpt,
            )

            messages = list(self._projector.project(tuple(messages), context_tokens=context_tokens))

            request = ModelRequest(
                model=self._model,
                system_prompt=ctx.system_prompt,
                messages= tuple(messages),
                cache_key=ctx.session_id,
                tools=schemas,
                max_tokens=self._max_tokens,
                context_edits=self._projector.server_edits,
            )

            if self._compactor is not None and not summary_failed:
                compacted = _Compacted()
                async for step_event in self._compact(ctx, request, context_tokens, force=False, result=compacted):
                    yield step_event
                if compacted.cancelled:
                    yield TurnEnded(stop_reason=StopReason.CANCELLED)
                    return
                summary_failed = compacted.failed
                if compacted.messages is not None:
                    messages = compacted.messages
                    reported, mark, pending = None, 0, None  # the old size describes the old history
                    request = request.model_copy(update={"messages": tuple(messages)})

            # only telemetry purposes, if we log it, all messages in given turn will be written in log.
            yield ModelCallStarted(request=request)

            # --- A. stream one response ---
            text_parts: list[str] = [] # text chunks generated by LLM
            calls: list[ToolCallReady] = [] # calls requested by LLM
            finished: ProviderFinished | None = None # turn of LLM has ended

            too_long: ProviderError | None = None
            stream = cancellable_stream(self._provider.stream(request), ctx.cancel)
            try:
                async with aclosing(stream) as events:
                    async for event in events:

                        match event:
                            case Heartbeat(): # only says "the connection is alive", and the loop ignores them.
                                pass
                            case TextChunk(text=text) if text:
                                text_parts.append(text)
                                yield TextDelta(text=text) # in our system it's called TextDelta
                            case ToolCallReady():
                                calls.append(event)
                            case ProviderRetrying(attempt=n, delay=d):
                                yield NoticeEmitted(text=f"Model unavailable, retrying in {d:.0f}s (attempt {n})…")
                            case ProviderFinished(): # loop will be over
                                finished = event
                                break
            except ProviderError as exc:
                if exc.kind is not ProviderErrorKind.CONTEXT_OVERFLOW or self._compactor is None or forced:
                    raise
                too_long = exc

            if too_long is not None:
                # Our size estimate was too low. Summarize what can go, then send the call again.
                forced = True
                compacted = _Compacted()
                async for step_event in self._compact(ctx, request, context_tokens, force=True, result=compacted):
                    yield step_event
                if compacted.cancelled:
                    yield TurnEnded(stop_reason=StopReason.CANCELLED)
                    return
                if compacted.messages is None:
                    raise too_long
                messages = compacted.messages
                reported, mark, pending = None, 0, None
                continue

            if finished is None:
                if ctx.cancel.is_set():
                    yield TurnEnded(stop_reason=StopReason.CANCELLED)
                    return
                raise ProviderContractError("provider stream ended without ProviderFinished")

            yield self._usage(finished)

            # deliver also applied edits.
            for edit in finished.applied_edits:
                yield ContextEdited(
                    edit=edit.kind,
                    cleared_tool_uses=edit.cleared_tool_uses,
                    cleared_input_tokens=edit.cleared_input_tokens,
                )

            if finished.usage.input_tokens:  # 0 means the provider didn't report usage
                pending = finished.usage.input_tokens + finished.usage.output_tokens


            # --- B. what did the model say? ---
            text = "".join(text_parts) # text for user.
            tool_calls = tuple(ready.call for ready in calls) # all calls

            if finished.stop_reason is ProviderStopReason.REFUSAL:
                if text:  # partial answer before the refusal
                    # no tool calls, because assistant has refused it, also leave out the provider block intentionally,
                    #   because it might contain tool calls in reasoning/thinking blocks
                    assistant = Message(role=Role.ASSISTANT, content=text)
                    messages.append(assistant)
                    yield AssistantMessageCompleted(message=assistant)
                detail = f" ({finished.refusal_detail})" if finished.refusal_detail else ""
                yield NoticeEmitted(level="warning", text=f"The model declined this request{detail}.")
                yield TurnEnded(stop_reason=StopReason.REFUSAL)
                return

            if not text and not tool_calls:
                # rare but just in case
                raise EmptyResponseError(
                    f"model returned no text and no tool calls (stop: {finished.stop_reason})"
                )

            assistant = Message(role=Role.ASSISTANT, content=text,
                                tool_calls=tool_calls, provider_blocks=finished.provider_blocks)
            messages.append(assistant)

            if pending is not None:  # output_tokens already covers this message
                reported, mark, pending = pending, len(messages), None

            yield AssistantMessageCompleted(message=assistant)

            # LLM only provided us text, so we finish this turn with just delivering the assystant message.
            if not calls:
                yield TurnEnded(stop_reason=_TURN_STOP.get(finished.stop_reason, StopReason.END_TURN))
                return

            # --- C. run the tools ---

            for batch in plan_batches(calls, ctx.tools):
                for ready in batch:
                    yield ToolCallStarted(call=ready.call)

                results = await wait_or_cancel(
                    run_batch(ctx.tools, batch, session_id=ctx.session_id, turn_id=ctx.turn_id),
                    ctx.cancel
                )
                if results is CANCELLED:
                    yield TurnEnded(stop_reason=StopReason.CANCELLED)
                    return
                for ready, result in zip(batch, results, strict=True):
                    messages.append(tool_result_message(ready.call, result))
                    yield ToolCallEnded(call=ready.call, result=result)

        yield TurnEnded(stop_reason=StopReason.MAX_STEPS)

    async def _compact(
        self, ctx: TurnContext, request: ModelRequest, context_tokens: int | None, *, force: bool, result: _Compacted,
    ) -> AsyncGenerator[Event]:
        """Summarize the older messages of ``request`` if that is worth it. Fills ``result``."""
        assert self._compactor is not None
        remove = self._compactor.plan(request.messages, context_tokens=context_tokens, force=force)
        if not remove:
            return
        yield NoticeEmitted(text="Summarizing the older messages to make room…")
        try:
            compaction = await wait_or_cancel(
                self._compactor.compact(request, remove=remove, context_tokens=context_tokens), ctx.cancel,
            )
        except (CompactionError, ProviderError) as exc:
            yield NoticeEmitted(level="warning", text=f"Could not summarize the older messages: {exc}")
            result.failed = True
            return
        if compaction is CANCELLED:
            result.cancelled = True
            return
        result.messages = list(compaction.apply(request.messages))
        yield HistoryCompacted(compaction=compaction)

    def _usage(self, finished: ProviderFinished) -> UsageReported:
        usage = finished.usage
        return UsageReported(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            model=self._model,
        )