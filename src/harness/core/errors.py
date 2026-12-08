from enum import StrEnum


class HarnessError(Exception):
    """Base class for all harness errors."""


class MaxInputCharsError(HarnessError):
    """Raised when the maximum number of input characters is exceeded."""


class ProviderContractError(HarnessError):
    """A provider broke the stream contract (e.g. no ProviderFinished at the end)."""

class EmptyResponseError(HarnessError):
    """The model returned no text and no tool calls."""

class SessionOwnershipError(HarnessError):
    """The session belongs to another user."""

class ProviderErrorKind(StrEnum):
    """Provider-neutral failure kinds. Adapters map vendor errors onto these."""

    RATE_LIMIT = "rate_limit"              # 429: wait (retry_after), then retry
    OVERLOADED = "overloaded"              # 503 / Anthropic 529: server busy, retry
    SERVER = "server"                      # other 5xx: retry
    TIMEOUT = "timeout"                    # request or idle timeout: retry
    CONNECTION = "connection"              # network failure: retry
    CONTEXT_OVERFLOW = "context_overflow"  # prompt too long: compact, then retry once (later)
    AUTH = "auth"                          # 401/403: fix the key, never retry
    QUOTA = "quota"                        # out of credits: never retry
    NOT_FOUND = "not_found"                # 404, e.g. unknown model: never retry
    BAD_REQUEST = "bad_request"            # 400/422: our request is wrong, never retry
    UNSUPPORTED = "unsupported"            # e.g. context_edits on a provider without them
    UNKNOWN = "unknown"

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
        kind:ProviderErrorKind=ProviderErrorKind.UNKNOWN,
        retryable: bool = False,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        if retry_after is not None and retry_after < 0:
            raise ValueError("retry_after must be >= 0")
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after = retry_after


