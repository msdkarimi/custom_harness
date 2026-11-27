import pytest

from harness.core import Engine
from harness.engines import FakeEngine
from harness.testing import EngineContract, EngineFactory
from harness.testing.utils import Script


class TestFakeEngineContract(EngineContract):

    @pytest.fixture()
    def make_engine(self)->EngineFactory:
        def factory(script:Script)->Engine:
            return FakeEngine(turns=script, chunk_size=4)
        return factory
