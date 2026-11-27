import logging
import sys

from harness.core import Engine, HarnessError
from harness.engines import EchoEngine
from harness.runtime import Session
from harness.sessions import JsonlConversationStore, NullEventSink
from harness.settings import Settings


def configure_logger(level:str)->None:
    """Third-party loggers at WARNING; harness loggers at `level`; everything to stderr."""

    logging.basicConfig(
        stream=sys.stderr,
        level=logging.WARNING,
        format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
    )
    logging.getLogger("harness").setLevel(level)



def build_engine(settings:Settings)->Engine:
    match settings.engine:
        case "echo":
            return EchoEngine(
                delay=settings.echo_eng_delay,
                chunk_size=settings.echo_eng_chunk_size,
            )

        case "loop" | "langgraph":
            raise HarnessError(f"engine {settings.engine!r} is not implemented yet")

        case _:
            raise HarnessError(f"engine {settings.engine!r} is not implemented")

def build_session(session_id:str, settings:Settings)->Session:

    store = JsonlConversationStore(
        settings.sessions_dir,
        durable=settings.store_durable,
        max_bytes=settings.store_max_bytes,
        max_items=settings.store_max_items,
    )
    sink = NullEventSink()

    return Session(
        session_id,
        engine=build_engine(settings),
        store=store,
        sink=sink,
        max_steps=settings.max_steps,
        max_input_chars=settings.max_input_chars,
    )