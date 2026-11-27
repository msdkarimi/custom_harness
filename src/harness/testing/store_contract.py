from pathlib import Path

import pytest

from harness.core import ConversationStore, Message, MessageOrigin, Role, ToolCall


def user(text:str)->Message:
    return Message(content=text, role=Role.USER)



class ConversationStoreContract:

    @pytest.fixture
    def store(self, tmp_path:Path)->ConversationStore:
        raise NotImplementedError("Provide stor fixture in the subclass.")


    async def test_unknow_session_isnot_served(self, store:ConversationStore)->None:
        assert await store.load("UnknownSession") == ()

    async def test_append_preserves_order(self, store:ConversationStore)->None:
        await store.append("s1", Message(content="1", role=Role.USER))
        await store.append("s1", Message(content="2", role=Role.USER))
        await store.append("s1", Message(content="3", role=Role.USER))

        assert [m.content for m in await store.load("s1")] == ["1", "2", "3"]

    async def test_load_return_tuple(self, store:ConversationStore)->None:
        await store.append("s1", Message(content="1", role=Role.USER))
        assert isinstance(await store.load("s1"), tuple)

    async def test_sessions_are_isolated(self, store:ConversationStore)->None:
        m1 = Message(content="1", role=Role.USER)
        m2 = Message(content="2", role=Role.SYSTEM)

        await store.append("s1", m1)
        await store.append("s2", m2)

        s1_messages = await store.load("s1")
        s2_messages = await store.load("s2")

        assert s1_messages[0].role != s2_messages[0].role
        assert s1_messages == (m1,) and s2_messages == (m2,)

    async def test_replace_overrides_old_messages(self, store:ConversationStore)->None:
        await store.append("s1", Message(content="1", role=Role.USER))
        await store.append("s1", Message(content="2", role=Role.SYSTEM))
        new_messages = [Message(content="3", role=Role.SYSTEM), Message(content="4", role=Role.USER)]

        await store.replace("s1", new_messages)

        assert await store.load("s1") == tuple(new_messages)

    async def test_replace_makes_its_own_copy_of_messages(self, store:ConversationStore)->None:
        _messages = [user("1"), user("2"), user("3")]
        await store.replace("s1", _messages)

        _messages.append(user("4"))

        assert await store.load("s1") == (user("1"), user("2"), user("3"))


    async def test_messages_round_trip_with_every_field(self, store: ConversationStore) -> None:
        call = ToolCall(
            id="call_1",
            name="read_file",
            arguments={"path": "a.txt", "opts": {"n": 2, "ratio": 0.5, "tags": ["x", "y"]}, "force": None},
        )
        conversation = (
            Message(role=Role.SYSTEM, content="You are helpful."),
            Message(role=Role.USER, content="read a.txt", origin=MessageOrigin.SYSTEM_REMINDER),
            Message(role=Role.ASSISTANT, tool_calls=(call,)),
            Message(role=Role.TOOL, content="file body", tool_call_id=call.id),
            Message(role=Role.ASSISTANT, content='unicode ✓ "quotes"\nsecond line'),
        )

        for message in conversation:
            await store.append("s1", message)

        assert await store.load("s1") == conversation


    @pytest.mark.parametrize(
        "content",
        [
            "first line\nsecond line",          # plain newline
            "windows\r\nline ending",           # CRLF
            "line\u2028separator",              # U+2028, may be written unescaped
            "paragraph\u2029separator",         # U+2029, may be written unescaped
            'quotes " and backslash \\ ',       # JSON escaping
            "tab\tand null\x00byte",            # control characters
            "unicode ✓ café 日本語 🙂",          # non-ASCII and emoji (outside the BMP)
            "",                                 # empty content
        ],
        ids=["newline", "crlf", "u2028", "u2029", "escapes", "control", "non_ascii", "empty"],
    )
    async def test_tricky_content_round_trips(self, store: ConversationStore, content: str) -> None:
        tricky = Message(role=Role.USER, content=content)
        after = Message(role=Role.USER, content="after")

        await store.append("s1", tricky)
        await store.append("s1", after)

        assert await store.load("s1") == (tricky, after)
