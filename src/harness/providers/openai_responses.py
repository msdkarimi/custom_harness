"""OpenAI Responses adapter (/v1/responses): reasoning and function tools together.

Stateless: OpenAI stores nothing (store=False) and we send the full history every time.
The model's output items (encrypted reasoning, messages, calls) are kept in
provider_blocks and sent back unchanged, so the model keeps its reasoning between steps.
"""

import json
from collections.abc import AsyncGenerator, Iterable
from typing import Any, Final

import openai
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponseOutputItemDoneEvent,
    ResponseRefusalDeltaEvent,
    ResponseTextDeltaEvent,
)

from harness.core import (
    Heartbeat,
    Message,
    ModelRequest,
    ProviderBlocks,
    ProviderError,
    ProviderEvent,
    ProviderFinished,
    ProviderStopReason,
    Role,
    TextChunk,
    ToolCallReady,
    ToolSchema,
    Usage,
    tool_call_ready,
)
from harness.core import (
    ProviderErrorKind as K,
)
from harness.providers.openai_chat import map_openai_error, stream_error_kind

_PROVIDER: Final = "openai_responses"  # marks the provider_blocks that this adapter can replay


class OpenAIResponsesProvider:
    """ModelProvider over Responses streaming."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        send_cache_key: bool = True,
        timeout: float = 600.0,
        client: openai.AsyncOpenAI | None = None,  # injectable for tests
    ) -> None:
        self._client = client or openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,  # RetryingProvider owns retries
            timeout=openai.Timeout(timeout, connect=10.0),
        )
        self._reasoning_effort = reasoning_effort
        self._send_cache_key = send_cache_key

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ProviderEvent]:
        if request.context_edits:
            raise ProviderError(
                "this adapter has no server-side context editing; use a client-side projector",
                kind=K.UNSUPPORTED,
                retryable=False,
            )

        try:
            stream = await self._client.responses.create(**self._params(request), stream=True)
        except openai.APIError as exc:
            raise map_openai_error(exc) from exc

        items: list[dict[str, Any]] = []
        calls: list[ToolCallReady] = []
        refusal: list[str] = []
        text_index: int | None = None
        final: ResponseCompletedEvent | ResponseIncompleteEvent | None = None

        try:
            async with stream:
                async for event in stream:
                    match event:
                        case ResponseTextDeltaEvent(delta=text, output_index=index) if text:
                            if text_index is not None and index != text_index:
                                yield TextChunk(text="\n\n")  # a second message in the same response
                            text_index = index
                            yield TextChunk(text=text)
                            continue
                        case ResponseRefusalDeltaEvent(delta=text):
                            refusal.append(text)
                        case ResponseOutputItemDoneEvent(item=item):
                            items.append(item.to_dict(mode="json", exclude_none=True, warnings=False))
                            if item.type == "function_call":
                                calls.append(tool_call_ready(item.call_id, item.name, item.arguments))
                        case ResponseCompletedEvent() | ResponseIncompleteEvent():
                            final = event
                        case ResponseFailedEvent(response=response):
                            error = response.error
                            raise _failed(error.code if error else None, error.message if error else "response failed")
                        case ResponseErrorEvent(code=code, message=message):
                            raise _failed(code, message)
                    yield Heartbeat()  # reasoning, tool-argument fragments, status events
        except openai.APIError as exc:
            raise map_openai_error(exc) from exc
        except json.JSONDecodeError as exc:
            raise ProviderError("model stream sent invalid JSON", kind=K.CONNECTION, retryable=True) from exc

        if final is None:
            raise ProviderError("model stream ended without a final event", kind=K.CONNECTION, retryable=True)

        stop = _stop_reason(final, refused=bool(refusal), has_calls=bool(calls))
        if stop is not ProviderStopReason.REFUSAL:  # never hand tool calls from a refused response to the loop
            for call in calls:
                yield call

        # A cut-off response may hold half-finished items: replay only complete ones.
        complete = isinstance(final, ResponseCompletedEvent) and stop is not ProviderStopReason.REFUSAL
        yield ProviderFinished(
            stop_reason=stop,
            usage=_usage(final.response.usage),
            refusal_detail="".join(refusal) or None,
            provider_blocks=ProviderBlocks(provider=_PROVIDER, blocks=tuple(items)) if complete else None,
        )

    def _params(self, request: ModelRequest) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": request.model,
            "input": to_responses_input(request.messages),
            "max_output_tokens": request.max_tokens,  # reasoning tokens count too
            "store": False,
        }
        if request.system_prompt:
            params["instructions"] = request.system_prompt
        if request.tools:
            params["tools"] = to_responses_tools(request.tools)
        if self._reasoning_effort is not None:
            params["reasoning"] = {"effort": self._reasoning_effort}
        if self._send_cache_key and request.cache_key:
            params["prompt_cache_key"] = request.cache_key
        return params


# ---------- pure mapping functions (easy to unit test) ----------


def to_responses_input(messages: Iterable[Message]) -> list[dict[str, Any]]:
    """One flat list of items. Here a tool call is its own item, not a field of the assistant message."""
    out: list[dict[str, Any]] = []
    for m in messages:
        match m.role:
            case Role.SYSTEM | Role.USER:
                out.append({"role": m.role.value, "content": m.content})
            case Role.ASSISTANT:
                out.extend(_assistant_items(m))
            case Role.TOOL:
                # no is_error field in this API: say it in the text
                output = f"ERROR: {m.content}" if m.is_error else m.content
                out.append({"type": "function_call_output", "call_id": m.tool_call_id, "output": output})
    return out


def _assistant_items(m: Message) -> list[dict[str, Any]]:
    blocks = m.provider_blocks
    if blocks is not None and blocks.provider == _PROVIDER:
        return [dict(block) for block in blocks.blocks]
    # Written by another adapter, or cut off: rebuild it from the text and the calls.
    items: list[dict[str, Any]] = [{"role": "assistant", "content": m.content}] if m.content else []
    items += [
        {
            "type": "function_call",
            "call_id": c.id,
            "name": c.name,
            "arguments": json.dumps(c.arguments, ensure_ascii=False),
        }
        for c in m.tool_calls
    ]
    return items


def to_responses_tools(tools: Iterable[ToolSchema]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": t.name,
            "description": t.description,
            "parameters": t.input_schema or {"type": "object", "properties": {}},
            "strict": False,  # if omitted, OpenAI may rewrite the schema and make optional arguments required
        }
        for t in tools
    ]


def _usage(u: Any) -> Usage:
    if u is None:
        return Usage()
    total = u.input_tokens or 0  # already includes cached tokens
    details = getattr(u, "input_tokens_details", None)
    read = min(getattr(details, "cached_tokens", None) or 0, total)
    write = min(getattr(details, "cache_write_tokens", None) or 0, total - read)
    return Usage(
        input_tokens=total,
        output_tokens=u.output_tokens or 0,
        cache_read_tokens=read,
        cache_write_tokens=write,
    )


def _stop_reason(
    final: ResponseCompletedEvent | ResponseIncompleteEvent, *, refused: bool, has_calls: bool
) -> ProviderStopReason:
    details = final.response.incomplete_details
    reason = details.reason if details else None
    if refused or reason == "content_filter":
        return ProviderStopReason.REFUSAL
    if isinstance(final, ResponseIncompleteEvent):
        return ProviderStopReason.MAX_TOKENS if reason == "max_output_tokens" else ProviderStopReason.OTHER
    return ProviderStopReason.TOOL_USE if has_calls else ProviderStopReason.END_TURN


def _failed(code: str | None, message: str) -> ProviderError:
    """The request was accepted (HTTP 200), but the response failed while streaming."""
    kind, retryable = stream_error_kind(code, message)
    return ProviderError(f"{code or 'error'}: {message}", kind=kind, retryable=retryable)