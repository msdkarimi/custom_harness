from pathlib import Path

import pytest


def test_torn_tail_logs_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    assert "Torn" in caplog.text