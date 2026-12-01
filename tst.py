import asyncio
from contextlib import aclosing


async def source():
    print("Opening:", asyncio.current_task().get_name())

    try:
        for i in range(3):
            await asyncio.sleep(0.5)

            print(
                "Reading:",
                asyncio.current_task().get_name()
            )

            yield i

    finally:
        print(
            "Closing:",
            asyncio.current_task().get_name()
        )


async def main():
    queue = asyncio.Queue(maxsize=1)

    async def pump():
        async with aclosing(source()) as items:
            async for item in items:
                await queue.put(item) # if queue is fulled, it will wait/suspend for producer to produce, or even when the queue is full it waits for que to have free space, right ?

        await queue.put(None)

    producer = asyncio.create_task(
        pump(),
        name="Producer"
    )

    while True:
        item = await queue.get()

        if item is None:
            break

        print("Consumer received:", item)

    await producer # gracefully wait for termination of function?


asyncio.run(main())