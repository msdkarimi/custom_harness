import asyncio
from collections.abc import AsyncGenerator, Awaitable, Iterable, Sequence
from contextlib import aclosing
from enum import Enum
from typing import Final, Literal

from harness.core import (
    ToolCallReady,
    ToolResult,
    ToolSpec,
    invalid_arguments_result,
    invoke_tool,
)


class Cancelled(Enum):
    """Returned instead of a result when ``cancel`` won the race."""

    TOKEN = "cancelled"


CANCELLED: Final = Cancelled.TOKEN


async def wait_or_cancel[T](work: Awaitable[T], cancel: asyncio.Event) -> T | Literal[Cancelled.TOKEN]:
    """Await ``work`` unless ``cancel`` is set first.

    On cancel, the work is cancelled and awaited, so its ``finally`` blocks have run
    before this returns. If both finish at the same moment, the result wins.
    """
    task = asyncio.ensure_future(work) # turn it to task and schedule it
    waiter = asyncio.ensure_future(cancel.wait())
    try:
        done, _ = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED) # wats of series of tasks based on return_when
    finally:
        waiter.cancel() # just is case that the cansel is not the first completed one
        if not task.done():
            task.cancel()

    if task in done:
        return task.result()

    await asyncio.wait({task})  # let the work finish its cleanup
    if not task.cancelled():
        task.exception()  # mark as retrieved; cancel still wins
    return CANCELLED


class _End:
    # just a type for successful termination of the task.
    pass


class _Failed:
    def __init__(self, error: Exception) -> None:
        self.error = error


_END: Final = _End()


async def cancellable_stream[T](source: AsyncGenerator[T], cancel: asyncio.Event) -> AsyncGenerator[T]:
    """Yield items from ``source`` until it ends or ``cancel`` is set."""

    # maxsize = 1 doesn't drain the whole stream into memory while the consumer is slow.
    queue: asyncio.Queue[T | _End | _Failed] = asyncio.Queue(maxsize=1)

    async def pump() -> None:
        try:
            async with aclosing(source) as items:
                async for item in items:
                    await queue.put(item)
        except Exception as exc:  # noqa: BLE001 - handed to the consumer
            await queue.put(_Failed(exc))
        else: # when try block is executed without exception. finally is not the case here because ot will be executed anyway.
            await queue.put(_END)
        # finally is not needed because aclosing(...) handles the termination, we do not have any other resources to worry about.

    producer = asyncio.create_task(pump()) # schedules pump, a task which is a future
    try:
        # consumer loop
        while True:
            item = await wait_or_cancel(queue.get(), cancel)
            if item is CANCELLED or isinstance(item, _End):
                return
            if isinstance(item, _Failed):
                raise item.error
            yield item
    finally:
        producer.cancel()
        await asyncio.wait({producer})  # provider stream is closed after this thanks fo aclosing(...)


async def run_tool_call(
    tools: Iterable[ToolSpec],
    ready: ToolCallReady,
    *,
    session_id: str,
    turn_id: str,
) -> ToolResult:
    """Run one call. Invalid arguments never reach the handler."""
    if ready.invalid_arguments is not None:
        return invalid_arguments_result(ready.call.name, ready.invalid_arguments)
    return await invoke_tool(tools, ready.call, session_id=session_id, turn_id=turn_id)

def plan_batches(
        calls: Sequence[ToolCallReady],
        tools: Iterable[ToolSpec]) -> list[list[ToolCallReady]]:
    """Group consecutive concurrency-safe calls; every other call runs alone,
        in order aske by model.
        for example:
            [c1, c2, c3]   → run together
            [c4]           → run alone
            [c5, c6]       → run together
        intentionally c5, c6 are not merged with c1, c2, c3; because model might want the results to be inorder.
        So the rule is to keep the model's order and run each unsafe call alone, as a barrier.
        """
    by_name = {t.name: t for t in tools}
    batches: list[list[ToolCallReady]] = []
    current: list[ToolCallReady] = []
    for ready in calls:
        spec = by_name.get(ready.call.name)
        safe = spec is not None and spec.concurrency_safe and ready.invalid_arguments is None
        if safe:
            current.append(ready)
            continue
        # if it is not safe we separate the given call
        if current:
            batches.append(current)
            current = []
        batches.append([ready])
    if current:
        batches.append(current)
    return batches


async def run_batch(
    tools: Iterable[ToolSpec],
    batch: Sequence[ToolCallReady],
    *,
    session_id: str,
    turn_id: str,) -> list[ToolResult]:
    """Run a batch concurrently; results come back in the batch's order."""
    tools = tuple(tools)
    return list(
        await asyncio.gather(*(
            run_tool_call(tools, ready, session_id=session_id, turn_id=turn_id) for ready in batch
        )))