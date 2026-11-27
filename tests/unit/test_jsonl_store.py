import logging
import os
from pathlib import Path

import pytest

from harness.core import Message, Role, ToolCall
from harness.sessions import (
    ChatHistoryReadError,
    InvalidSessionIdError,
    JsonlConversationStore,
)

HISTORY = "chat_history.jsonl"

def get_history_path(tmp_path: Path, session_id: str = "s1") -> Path:
    return tmp_path / session_id / HISTORY


def message(role:Role=Role.USER,  content:str="hello", tool_calls:tuple[ToolCall,...]=(), tool_call_id:str|None=None) -> Message:
    match role:
        case Role.ASSISTANT:
            return Message(role=Role.ASSISTANT, content=content, tool_calls=tool_calls, tool_call_id= tool_call_id)
        case Role.SYSTEM:
            return Message(role=Role.SYSTEM, content=content, tool_calls=tool_calls, tool_call_id= tool_call_id)
        case _:
            return Message(role=Role.USER, content=content, tool_calls=tool_calls, tool_call_id= tool_call_id)

async def test_torn_tail_logs_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    file = tmp_path / "s1" / "chat_history.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b'{"half')

    store = JsonlConversationStore(tmp_path)
    message = Message(role=Role.USER, content="hello")

    with caplog.at_level(logging.WARNING, logger="harness.sessions.jsonl"):
        await store.append("s1", message)

    assert file.read_bytes() == b'{"half\n' + message.model_dump_json().encode() + b'\n'
    assert "Torn trailing line" in caplog.text

async def test_unsafe_session_id_is_rejected(tmp_path: Path) -> None:
    store = JsonlConversationStore(tmp_path)
    message = Message(role=Role.USER, content="hello")

    with pytest.raises(InvalidSessionIdError):
        await store.append("s@1", message)


async def test_load_skips_torn_line(tmp_path:Path, caplog: pytest.LogCaptureFixture) -> None:
    session_id = "s1"
    file = tmp_path / session_id / "chat_history.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)

    message = Message(role=Role.USER, content="hello")

    file.write_bytes(message.model_dump_json().encode("utf-8") + b"\n" + b'{"half')

    store = JsonlConversationStore(tmp_path)

    with caplog.at_level(logging.WARNING, logger="harness.sessions.jsonl"):
         msgs = await store.load(session_id)

    assert "Skipped" in caplog.text
    assert msgs == (message,)


async def test_load_missing_session_returns_empty(tmp_path: Path) -> None:

    store = JsonlConversationStore(tmp_path)
    msgs = await store.load(session_id="s1")

    assert msgs == ()


async def test_load_returns_appended_messages_in_order(tmp_path: Path) -> None:
    session_id = "s123"
    store = JsonlConversationStore(tmp_path)


    messages = [
        Message(role=Role.USER, content="hello"),
        Message(role=Role.ASSISTANT, tool_call_id="123", tool_calls=(ToolCall(id="1234", name="greeting", arguments={"user_msg":"hello"}),)),
        Message(role=Role.SYSTEM, content="you are helpful assistant"),
    ]

    for msg in messages:
        await store.append(session_id, msg)


    msgs = await store.load(session_id=session_id)
    assert msgs == tuple(messages)


async def test_reopened_store_loads_same_messages(tmp_path: Path) -> None:
    messages = (
        Message(role=Role.USER, content="hello"),
        Message(role=Role.ASSISTANT, content="hi there"),
    )
    first = JsonlConversationStore(tmp_path)
    for message in messages:
        await first.append("s1", message)
    del first                                      # the "process" that wrote them is gone

    second = JsonlConversationStore(tmp_path)      # a fresh store on the same folder
    assert await second.load("s1") == messages


@pytest.mark.parametrize("bad_id", ["../escape", "a/b", "", "s@1", "."])
async def test_load_rejects_unsafe_session_id(tmp_path: Path, bad_id: str) -> None:
    store = JsonlConversationStore(tmp_path)

    with pytest.raises(InvalidSessionIdError):
        await store.load(bad_id)


async def test_load_writes_quarantine_copy_of_corrupt_file(tmp_path: Path) -> None:
    store = JsonlConversationStore(tmp_path)
    await store.append("s1", message())
    path = get_history_path(tmp_path)
    with path.open("ab") as f:
        f.write(b'{"half')
    original = path.read_bytes()

    await store.load("s1")

    assert path.with_name(HISTORY + ".corrupt").read_bytes() == original


async def test_quarantine_copy_is_written_only_once(tmp_path: Path) -> None:
    store = JsonlConversationStore(tmp_path)
    await store.append("s1", message())
    path = get_history_path(tmp_path)
    with path.open("ab") as f:
        f.write(b'{"first torn')
    await store.load("s1")
    quarantine = path.with_name(HISTORY + ".corrupt")
    first_copy = quarantine.read_bytes()

    with path.open("ab") as f:
        f.write(b'\n{"second torn')
    await store.load("s1")

    assert quarantine.read_bytes() == first_copy

async def test_clean_file_writes_no_quarantine(tmp_path: Path) -> None:
    store = JsonlConversationStore(tmp_path)
    await store.append("s1", message())

    await store.load("s1")

    assert not get_history_path(tmp_path).with_name(HISTORY + ".corrupt").exists()


async def test_blank_lines_are_not_corruption(tmp_path: Path) -> None:
    path = get_history_path(tmp_path)
    path.parent.mkdir()
    path.write_bytes(b"\n\n" + message().model_dump_json().encode() + b"\n\n")

    assert await JsonlConversationStore(tmp_path).load("s1") == (message(),)
    assert not path.with_name(HISTORY + ".corrupt").exists()


async def test_corrupt_lines_are_summarised_in_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = get_history_path(tmp_path)
    path.parent.mkdir()
    good = message().model_dump_json().encode()
    path.write_bytes(good + b"\nbad one\n" + good + b"\nbad two")

    with caplog.at_level(logging.WARNING, logger="harness.sessions.jsonl"):
        messages = await JsonlConversationStore(tmp_path).load("s1")

    assert messages == (message(), message())
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Skipped 2 corrupt line(s)" in warnings[0].getMessage()
    assert "first at line 2" in warnings[0].getMessage()

async def test_load_rejects_file_over_byte_limit(tmp_path: Path) -> None:
    await JsonlConversationStore(tmp_path).append("s1", message())
    reader = JsonlConversationStore(tmp_path, max_bytes=10)

    with pytest.raises(ChatHistoryReadError, match="read limit"):
        await reader.load("s1")

async def test_load_accepts_file_exactly_at_byte_limit(tmp_path: Path) -> None:
    await JsonlConversationStore(tmp_path).append("s1", message())
    size = get_history_path(tmp_path).stat().st_size
    reader = JsonlConversationStore(tmp_path, max_bytes=size)

    assert await reader.load("s1") == (message(),)

async def test_load_rejects_too_many_messages(tmp_path: Path) -> None:
    writer = JsonlConversationStore(tmp_path)
    await writer.append("s1", message())
    await writer.append("s1", message())
    reader = JsonlConversationStore(tmp_path, max_items=1)

    with pytest.raises(ChatHistoryReadError, match="message limit"):
        await reader.load("s1")


async def test_load_accepts_exactly_max_items(tmp_path: Path) -> None:
    writer = JsonlConversationStore(tmp_path)
    await writer.append("s1", message())
    await writer.append("s1", message())

    reader = JsonlConversationStore(tmp_path, max_items=2)

    assert await reader.load("s1") == (message(), message())

@pytest.mark.parametrize(("store_max_bytes", "store_max_items"), [(0, None), (-1, None), (None, 0)])
def test_invalid_limits_are_rejected(
    tmp_path: Path, store_max_bytes: int | None, store_max_items: int | None
) -> None:
    with pytest.raises(ValueError):
        JsonlConversationStore(tmp_path, max_bytes=store_max_bytes, max_items=store_max_items)


async def test_load_refuses_symlink(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.jsonl"
    target.write_bytes(message().model_dump_json().encode() + b"\n")
    path = get_history_path(tmp_path)
    path.parent.mkdir()
    path.symlink_to(target)

    with pytest.raises(ChatHistoryReadError, match="not a regular file"):
        await JsonlConversationStore(tmp_path).load("s1")


async def test_replace_removes_orphan_temp_files(tmp_path: Path) -> None:
    store = JsonlConversationStore(tmp_path)
    await store.append("s1", message())
    orphan = get_history_path(tmp_path).with_name(f"{HISTORY}.xyz.tmp")
    orphan.write_bytes(b"left over from a crash")

    await store.replace("s1", [message()])

    assert not orphan.exists()

async def test_replace_leaves_no_temp_files(tmp_path: Path) -> None:
    store = JsonlConversationStore(tmp_path)

    await store.replace("s1", [message()])

    assert list(get_history_path(tmp_path).parent.glob("*.tmp")) == []


async def test_failed_replace_keeps_old_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JsonlConversationStore(tmp_path)
    old = Message(role=Role.USER, content="old")
    await store.append("s1", old)

    def boom(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        await store.replace("s1", [Message(role=Role.USER, content="new")])
    monkeypatch.undo()

    assert await store.load("s1") == (old,)
    assert list(get_history_path(tmp_path).parent.glob("*.tmp")) == []


async def test_replace_survives_reopen(tmp_path: Path) -> None:
    new = (Message(role=Role.USER, content="new"),)
    await JsonlConversationStore(tmp_path).replace("s1", new)

    assert await JsonlConversationStore(tmp_path).load("s1") == new