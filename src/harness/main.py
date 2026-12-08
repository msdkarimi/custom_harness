import argparse
import asyncio
import signal
import sys
from collections.abc import Sequence
from uuid import uuid4

from pydantic import ValidationError

from harness.bootstrap import build_session, configure_logger
from harness.clients.cli import Repl
from harness.core import HarnessError
from harness.runtime import Session
from harness.settings import Settings


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="harness", description="Chat with the harness in the terminal.")
    parser.add_argument("--session", help="session id to create or resume (default: a new one)")
    return parser.parse_args(argv)


async def _read_line() -> str | None:
    # input() blocks, so it runs in a thread; the event loop stays free for signals.
    try:
        return await asyncio.to_thread(input, "> ")
    except EOFError:
        return None


async def _chat(session: Session, session_id: str) -> None:
    repl = Repl(session, read_line=_read_line, out=sys.stdout)
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, repl.on_interrupt)  # macOS/Linux only
    try:
        history = await session.history()
        if history:
            print(f"resumed session {session_id} ({len(history)} messages)")
        else:
            print(f"new session {session_id}")
        await repl.run()
    finally:
        # default behaviour
        loop.remove_signal_handler(signal.SIGINT)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the terminal chat. Returns the process exit code."""
    args = _parse_args(argv)

    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"harness: invalid settings\n{exc}", file=sys.stderr)
        return 2

    configure_logger(settings.log_level)
    session_id = args.session or uuid4().hex

    try:
        session = build_session(session_id, settings, user_id=settings.user_id)
        asyncio.run(_chat(session, session_id))
    except HarnessError as exc:
        # Expected failures (unknown engine, bad session id, unreadable history): one line, no traceback.
        print(f"harness: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())