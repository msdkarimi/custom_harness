import asyncio
import random
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing

from pydantic import Field

from harness.core import (
    HarnessModel,
    Heartbeat,
    ModelProvider,
    ModelRequest,
    ProviderError,
    ProviderErrorKind,
    ProviderEvent,
    ProviderRetrying,
)


class RetryPolicy(HarnessModel):
    max_attempts: int = Field(default=4, ge=1)
    base_delay: float = Field(default=1.0, gt=0)
    max_delay: float = Field(default=30.0, gt=0)


class IdleTimeoutProvider:
    """Fails a stream that sends nothing for ``idle_seconds`` (retryable).
    Case: a connection can stay open but stop sending data. With no timeout,
        the turn hangs until the user presses Ctrl+C.
    """

    def __init__(self, inner: ModelProvider, *, idle_seconds: float = 120.0) -> None:
        if idle_seconds <= 0:
            raise ValueError("idle_seconds must be greater than Zero")
        self._model = inner
        self._idle = idle_seconds

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ProviderEvent]:
        async with aclosing(self._model.stream(request)) as events:
            while True:
                try:
                    async with asyncio.timeout(self._idle):
                        event = await anext(events)
                except StopAsyncIteration: # state of exhaustion, no more item to iterate over.
                    return
                except TimeoutError:
                    raise ProviderError(
                        f"model stream sent nothing for {self._idle:g}s", retryable=True,
                        kind=ProviderErrorKind.TIMEOUT
                    ) from None # to suppresses the original exception, so just ProviderError will be shown
                yield event


class RetryingProvider:
    """Retries retryable ProviderErrors, but only if nothing was yielded yet."""

    def __init__(
        self,
        inner: ModelProvider,
        policy: RetryPolicy | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._model = inner
        self._policy = policy or RetryPolicy()
        self._sleep = sleep
        self._jitter = jitter # to avoid multiple retries at same time!

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ProviderEvent]:
        attempt = 1
        while True:
            produced = False # check to make sure the stream has not done yet.
            try:
                async with aclosing(self._model.stream(request)) as events:
                    async for event in events:
                        # HB is not considered as produced results to deliver to user
                        if not isinstance(event, Heartbeat):
                            produced = True
                        yield event
                return
            except ProviderError as exc:
                if produced or not exc.retryable or attempt >= self._policy.max_attempts:
                    raise # no retry because model has yield some tokens so far
                delay = self._delay(attempt, exc.retry_after)
                yield ProviderRetrying(attempt=attempt, delay=delay, error=str(exc))
                await self._sleep(delay) # avoid immediate retry
                attempt += 1

    def _delay(self, attempt: int, retry_after: float|None) -> float:
        if retry_after is not None:  # the server said how long to wait
            return min(retry_after, self._policy.max_delay)
        backoff = min(self._policy.max_delay, self._policy.base_delay * 2.0 ** (attempt - 1))
        return backoff * (0.5 + self._jitter() / 2)  # jitter: avoid synchronized retries