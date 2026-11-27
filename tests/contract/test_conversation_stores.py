from pathlib import Path

import pytest

from harness.core import ConversationStore
from harness.sessions import InMemoryConversationStore, JsonlConversationStore
from harness.testing import ConversationStoreContract


class TestInMemoryConversationStore(ConversationStoreContract):
    @pytest.fixture
    def store(self, tmp_path: Path)->ConversationStore:
        return InMemoryConversationStore()


class TestJsonlConversationStore(ConversationStoreContract):
    @pytest.fixture
    def store(self, tmp_path: Path) -> ConversationStore:
        return JsonlConversationStore(tmp_path)



