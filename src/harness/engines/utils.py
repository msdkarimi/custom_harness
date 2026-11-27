from collections.abc import Iterator


def chunk_text(text: str, size: int) -> Iterator[str]:
    """Split ``text`` into pieces of at most ``size`` characters, for streaming as deltas."""
    if size < 1:
        raise ValueError("size must be >= 1")
    for start in range(0, len(text), size):
        yield text[start : start + size]