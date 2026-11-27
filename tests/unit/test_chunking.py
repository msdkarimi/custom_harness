import pytest

from harness.engines.utils import chunk_text


@pytest.mark.parametrize(
    ("text", "size", "expected"),
    [
        ("abcdef", 2, ["ab", "cd", "ef"]),  # divides evenly
        ("abcde", 2, ["ab", "cd", "e"]),    # leftover piece
        ("abc", 10, ["abc"]),               # smaller than one chunk
        ("", 3, []),                        # nothing to stream
    ],
    ids=["even", "remainder", "short", "empty"],
)
def test_chunk_text(text: str, size: int, expected: list[str]) -> None:
    assert list(chunk_text(text, size)) == expected


def test_chunk_size_must_be_positive() -> None:
    with pytest.raises(ValueError):
        list(chunk_text("abc", 0))  # list() is needed: a generator runs only when iterated