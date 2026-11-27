from harness.core import Message, Role, ToolCall
from harness.runtime.repair import INTERRUPTED_TOOL_RESULT, repair_tool_history


def call(call_id: str, name: str = "read") -> ToolCall:
    return ToolCall(id=call_id, name=name)


def asst(*calls: ToolCall, content: str = "") -> Message:
    return Message(role=Role.ASSISTANT, content=content, tool_calls=calls)


def result(call_id: str, content: str = "ok") -> Message:
    return Message(role=Role.TOOL, content=content, tool_call_id=call_id)


def user(text: str = "hi") -> Message:
    return Message(role=Role.USER, content=text)


def placeholder(call_id: str, name: str = "read") -> Message:
    return Message(
        role=Role.TOOL,
        content=INTERRUPTED_TOOL_RESULT.format(name=name),
        tool_call_id=call_id,
        is_error=True,
    )

def test_clean_history_is_unchanged()-> None:
    history = (user(), asst(call("a")), result("a"), asst(content="done"))
    report = repair_tool_history(history)
    assert report.messages == history
    assert not report.changed

def test_trailing_dangling_calls_get_placeholders_in_call_order()->None:
    history = (user(), asst(call("a", "read"), call("b", "grep")))
    report = repair_tool_history(history)
    assert report.messages == (*history, placeholder("a", "read"), placeholder("b", "grep"))
    assert report.inserted == 2
    assert all(m.is_error for m in report.messages[2:])

def test_partly_answered_run_gets_placeholder_after_existing_result()->None:
    history = (user(), asst(call("a"), call("b")), result("a"))
    report = repair_tool_history(history)
    assert report.messages == (*history, placeholder("b"))

def test_dangling_call_in_the_middle_is_closed_before_next_message()->None:
    history = (user("one"), asst(call("a")), user("two"), asst(content="hello"))
    report = repair_tool_history(history)
    assert report.messages == (
        user("one"), asst(call("a")), placeholder("a"), user("two"), asst(content="hello"),
    )

def test_duplicate_result_keeps_the_last_one()->None:
    history = (user(), asst(call("a")), result("a", "first"), result("a", "second"))
    report = repair_tool_history(history)
    assert report.messages == (user(), asst(call("a")), result("a", "second"))
    assert report.duplicates_removed == 1
    assert report.inserted == 0

def test_orphan_result_without_assistant_is_stripped()->None:
    history = (result("x"), user())
    report = repair_tool_history(history)
    assert report.messages == (user(),)
    assert report.stripped_ids == ("x",)

def test_result_after_user_message_is_stripped_and_call_backfilled()->None:
    history = (user("one"), asst(call("a")), user("two"), result("a"))
    report = repair_tool_history(history)
    assert report.messages == (user("one"), asst(call("a")), placeholder("a"), user("two"))
    assert report.stripped_ids == ("a",)
    assert report.inserted == 1

def test_result_for_another_runs_call_is_stripped()->None:
    history = (asst(call("a")), result("a"), user(), asst(call("b")), result("a"), result("b"))
    report = repair_tool_history(history)
    assert report.messages == (asst(call("a")), result("a"), user(), asst(call("b")), result("b"))
    assert report.stripped_ids == ("a",)

def test_repair_is_idempotent()->None:
    messy = (
        result("orphan"),
        user(),
        asst(call("a"), call("b")),
        result("a", "1"),
        result("a", "2"),
        user("two"),
        asst(call("c")),
    )
    once = repair_tool_history(messy)
    twice = repair_tool_history(once.messages)
    assert once.changed
    assert once.inserted == 2 # 2 placeholders
    assert once.stripped_ids == ("orphan", )
    assert twice.messages == once.messages
    assert not twice.changed

def test_assistant_text_without_calls_is_left_alone()->None:
    history = (user(), asst(content="just text"), user("again"))
    assert not repair_tool_history(history).changed

def test_empty_history()->None:
    report = repair_tool_history(())
    assert report.messages == ()
    assert not report.changed