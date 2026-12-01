"""
In this script is home for all possible error handlings in the harness. ;)
"""
class HarnessError(Exception):
    """Base class for all harness errors."""


class MaxInputCharsError(HarnessError):
    """Raised when the maximum number of input characters is exceeded."""


class ProviderContractError(HarnessError):
    """A provider broke the stream contract (e.g. no ProviderFinished at the end)."""

class EmptyResponseError(HarnessError):
    """The model returned no text and no tool calls."""

class ProviderError(HarnessError):
    """A model provider call failed.

    ``retryable`` is True for temporary failures (rate limit, overload,
    timeout, connection lost) and False for ones that will fail again
    (bad request, auth, model not found). ``retry_after`` is the server's
    requested wait in seconds, when it gave one.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        if retry_after is not None and retry_after < 0:
            raise ValueError("retry_after must be >= 0")
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after = retry_after


