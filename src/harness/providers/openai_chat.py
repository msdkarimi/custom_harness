"""OpenAI Chat Completions adapter.

One adapter for OpenAI and every server that speaks /v1/chat/completions
(Ollama, vLLM, llama.cpp, LM Studio, hosted Qwen/Llama endpoints): set base_url.
Chat Completions returns no signed reasoning, so provider_blocks is always None.
"""

import json
import uuid
from collections.abc import AsyncGenerator, Iterable
from typing import Any, Literal

import openai
from pydantic import BaseModel, Field

from harness.core import (
    Heartbeat,
    ModelRequest,
    ProviderError,
    ProviderEvent,
    ProviderFinished,
    ProviderStopReason,
    Role,
    TextChunk,
    ToolSchema,
    Usage,
    tool_call_ready,
)
from harness.core import (
    ProviderErrorKind as K,
)

_STOP = {
    "stop": ProviderStopReason.END_TURN,
    "tool_calls": ProviderStopReason.TOOL_USE,
    "function_call": ProviderStopReason.TOOL_USE,  # legacy name some servers still send
    "length": ProviderStopReason.MAX_TOKENS,
    "content_filter": ProviderStopReason.REFUSAL,
}

_OVERFLOW_HINTS = ("context_length_exceeded", "maximum context length", "context window", "too many tokens")


class _CallBuilder(BaseModel):
    id:str = ""
    name:str = ""
    args:list[str] = Field(default_factory=list)



class OpenAIChatProvider:
    """ModelProvider over Chat Completions streaming."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        include_usage: bool = True,
        max_tokens_param: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens",
        send_cache_key: bool = True,
        timeout: float = 600.0,
        client: openai.AsyncOpenAI | None = None,  # injectable for tests
        reasoning_effort: str | None = None,
    ) -> None:
        self._client = client or openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,  # RetryingProvider owns retries; SDK retries would double them
            timeout=openai.Timeout(timeout, connect=10.0),
        )
        self._include_usage = include_usage
        self._max_tokens_param = max_tokens_param
        self._send_cache_key = send_cache_key
        self._reasoning_effort = reasoning_effort

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ProviderEvent]:
        if request.context_edits:
            raise ProviderError(
                "Chat Completions has no server-side context editing; use a client-side projector",
                kind=K.UNSUPPORTED,
                retryable=False,
            )

        if any(m.images for m in request.messages):
            raise ProviderError(
                "Chat Completions cannot return pictures from a tool; set HARNESS_OPENAI_API=responses",
                kind=K.UNSUPPORTED,
            retryable = False,)

        try:

            params = self._params(request)
            stream = await self._client.chat.completions.create(**params, stream=True)
        except openai.APIError as exc:
            raise map_openai_error(exc) from exc

        builders: dict[int, _CallBuilder] = {}
        refusal: list[str] = []
        finish: str | None = None
        usage = Usage()

        try:
            async with stream:
                async for chunk in stream:
                    emitted = False
                    if chunk.usage is not None:  # with include_usage: the last chunk, choices == []
                        usage = _usage(chunk.usage)

                    for choice in chunk.choices[:1]:  # we never ask for n > 1
                        delta = choice.delta
                        if delta.content:
                            yield TextChunk(text=delta.content)
                            emitted = True
                        if text := getattr(delta, "refusal", None):
                            refusal.append(text)
                        for tc in delta.tool_calls or ():
                            index = tc.index if tc.index is not None else len(builders)
                            b = builders.setdefault(index, _CallBuilder())
                            if tc.id:
                                b.id = tc.id
                            if tc.function is not None:
                                if tc.function.name and not b.name:
                                    b.name = tc.function.name
                                if tc.function.arguments:
                                    b.args.append(tc.function.arguments)
                        if choice.finish_reason:
                            finish = choice.finish_reason

                    if not emitted:
                        yield Heartbeat()  # tool-arg fragments, role-only deltas, usage chunk

        except openai.APIError as exc:
            raise map_openai_error(exc) from exc
        except json.JSONDecodeError as exc:
            raise ProviderError("model stream sent invalid JSON", kind=K.CONNECTION, retryable=True) from exc

        if finish is None:
            raise ProviderError("model stream ended without a finish_reason", kind=K.CONNECTION, retryable=True)

        refused = finish == "content_filter" or bool(refusal)
        if not refused:  # never hand tool calls from a refused response to the loop
            for index in sorted(builders):
                b = builders[index]
                if not b.name:
                    raise ProviderError("model returned a tool call without a name", kind=K.UNKNOWN)
                call_id = b.id or f"call_{uuid.uuid4().hex[:24]}"  # some local servers omit ids
                yield tool_call_ready(call_id, b.name, "".join(b.args))

        yield ProviderFinished(
            stop_reason=_stop_reason(finish, refused=refused, has_calls=bool(builders)),
            usage=usage,
            refusal_detail="".join(refusal) or None,
        )

    def _params(self, request: ModelRequest) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": request.model,
            "messages": to_openai_messages(request),
            self._max_tokens_param: request.max_tokens,
        }
        if request.tools:
            params["tools"] = to_openai_tools(request.tools)
        if self._reasoning_effort is not None:
            params["reasoning_effort"] = self._reasoning_effort
        if self._include_usage:
            params["stream_options"] = {"include_usage": True}
        if self._send_cache_key and request.cache_key:
            params["extra_body"] = {"prompt_cache_key": request.cache_key}
        return params


# ---------- pure mapping functions (easy to unit test) ----------


def to_openai_messages(request: ModelRequest) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if request.system_prompt:
        out.append({"role": "system", "content": request.system_prompt})
    for m in request.messages:
        match m.role:
            case Role.SYSTEM | Role.USER:
                out.append({"role": m.role.value, "content": m.content})
            case Role.ASSISTANT:
                msg: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)},
                        }
                        for c in m.tool_calls
                    ]
                out.append(msg)
            case Role.TOOL:
                # no is_error field in this API: say it in the text
                content = f"ERROR: {m.content}" if m.is_error else m.content
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": content})
    return out


def to_openai_tools(tools: Iterable[ToolSchema]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema or {"type": "object", "properties": {}},
            },
        }
        for t in tools
    ]


def _usage(u: Any) -> Usage:
    prompt = u.prompt_tokens or 0  # OpenAI's prompt_tokens already includes cached tokens
    details = getattr(u, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", None) or 0) if details is not None else 0
    return Usage(
        input_tokens=prompt,
        output_tokens=u.completion_tokens or 0,
        cache_read_tokens=min(cached, prompt),
    )


def _stop_reason(finish: str, *, refused: bool, has_calls: bool) -> ProviderStopReason:
    if refused:
        return ProviderStopReason.REFUSAL
    stop = _STOP.get(finish, ProviderStopReason.OTHER)
    if has_calls and stop is ProviderStopReason.END_TURN:
        return ProviderStopReason.TOOL_USE  # several local servers say "stop" even with tool calls
    return stop


def _retry_after(exc: openai.APIStatusError) -> float | None:
    headers = exc.response.headers
    if (ms := headers.get("retry-after-ms")) is not None:
        try:
            return float(ms) / 1000
        except ValueError:
            pass
    try:
        return float(headers["retry-after"])
    except (KeyError, ValueError):
        return None  # missing, or an HTTP-date we don't parse


def _is_overflow(exc: openai.APIStatusError) -> bool:
    # OpenAI sets code; local servers often only say it in the message
    text = f"{exc.code or ''} {exc.message}".lower()
    return any(hint in text for hint in _OVERFLOW_HINTS)


def stream_error_kind(*parts: str | None) -> tuple[K, bool]:
    text = " ".join(part or "" for part in parts).lower()
    if "insufficient_quota" in text:
        return K.QUOTA, False
    if any(hint in text for hint in _OVERFLOW_HINTS):
        return K.CONTEXT_OVERFLOW, False
    if "rate_limit" in text:
        return K.RATE_LIMIT, True
    if "overloaded" in text:
        return K.OVERLOADED, True
    if "server_error" in text:
        return K.SERVER, True
    return K.UNKNOWN, False


def map_openai_error(exc: openai.APIError) -> ProviderError:
    status = getattr(exc, "status_code", None)
    match exc:
        case openai.APITimeoutError():  # before APIConnectionError: it's a subclass
            kind, retry = K.TIMEOUT, True
        case openai.APIConnectionError():
            kind, retry = K.CONNECTION, True
        case openai.RateLimitError():
            kind, retry = (K.QUOTA, False) if exc.code == "insufficient_quota" else (K.RATE_LIMIT, True)
        case openai.AuthenticationError() | openai.PermissionDeniedError():
            kind, retry = K.AUTH, False
        case openai.NotFoundError():
            kind, retry = K.NOT_FOUND, False
        case openai.BadRequestError() | openai.UnprocessableEntityError():
            kind, retry = (K.CONTEXT_OVERFLOW if _is_overflow(exc) else K.BAD_REQUEST), False
        case openai.InternalServerError():
            kind, retry = (K.OVERLOADED if status == 503 else K.SERVER), True
        case _:
            kind, retry = stream_error_kind(exc.code, exc.type, exc.message)
    retry_after = _retry_after(exc) if isinstance(exc, openai.APIStatusError) else None
    return ProviderError(str(exc), kind=kind, retryable=retry, status_code=status, retry_after=retry_after)