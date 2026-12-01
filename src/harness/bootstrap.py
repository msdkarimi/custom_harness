import logging
import sys

from harness.core import Engine, HarnessError, PruningPolicy, NO_PRUNING
from harness.engines import EchoEngine
from harness.runtime import Session
from harness.sessions import JsonlConversationStore, NullEventSink, JsonlEventLog
from harness.settings import Settings


def configure_logger(level:str)->None:
    """Third-party loggers at WARNING; harness loggers at `level`; everything to stderr."""

    logging.basicConfig(
        stream=sys.stderr,
        level=logging.WARNING,
        format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
    )
    logging.getLogger("harness").setLevel(level)

def build_pruning(settings: Settings) -> PruningPolicy:
    if not settings.prune_enabled:
        return NO_PRUNING
    return PruningPolicy(
        context_window_tokens=settings.prune_ctx_win_tokens,
        trigger_ratio=settings.prune_trigger_ratio,
        chars_per_token=settings.prune_chars_per_token,
        keep_last_turns=settings.prune_keep_last_turns,
        hard_clear_after_turns=settings.prune_hard_clear_after_turns,
        soft_trim_threshold=settings.prune_soft_trim_threshold,
        soft_trim_head=settings.prune_soft_trim_head,
        soft_trim_tail=settings.prune_soft_trim_tail,
    )

def build_engine(settings:Settings, pruning: PruningPolicy=NO_PRUNING)->Engine:
    match settings.engine:
        case "echo":
            return EchoEngine(
                delay=settings.echo_eng_delay,
                chunk_size=settings.echo_eng_chunk_size,
            )

        case "loop":
            prune_policy = pruning
            raise HarnessError(f"engine {settings.engine!r} is not implemented yet")
            # return LoopEngine(
            #     ModelProvider(),
            #     model="gpt-6.2",
            #     pruning= prune_policy ,
            #     max_tokens=settings.max_tokens,
            # )

        case "langgraph":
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
    # sink = FanOutSink(telemetry_a, telemetry_b) # one needed!

    event_log = JsonlEventLog(settings.sessions_dir, durable=settings.store_durable)

    prune_policy = build_pruning(settings)

    return Session(
        session_id,
        engine=build_engine(settings, prune_policy),
        store=store,
        sink=sink,
        max_steps=settings.max_steps,
        max_input_chars=settings.max_input_chars,
        pruning=prune_policy,
        event_log=event_log,
    )