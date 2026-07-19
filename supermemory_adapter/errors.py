"""Failure classification for the Supermemory adapter.

Every remote failure is classified as retryable or permanent before any retry
is attempted (plan section 15). Errors never carry secrets: HTTP bodies are
truncated and headers are stripped before they reach an exception message.
"""

from __future__ import annotations

RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
# 409 is retryable only when it is part of idempotency reconciliation; the
# ingestion engine decides that at the call site, so it is not listed here.
PERMANENT_HTTP_STATUSES = frozenset({400, 401, 403, 404, 405, 413, 422})

BODY_SNIPPET_MAX_CHARS = 500


def body_snippet(body: str | bytes | None) -> str:
    """Return a short, printable, secret-free snippet of a response body."""
    if body is None:
        return ""
    if isinstance(body, bytes):
        try:
            body = body.decode("utf-8", errors="replace")
        except Exception:
            return "<undecodable body>"
    body = body.strip()
    if len(body) > BODY_SNIPPET_MAX_CHARS:
        return body[:BODY_SNIPPET_MAX_CHARS] + "...<truncated>"
    return body


class SupermemoryAdapterError(RuntimeError):
    """Base class for all adapter errors."""


class ConfigurationError(SupermemoryAdapterError):
    """Invalid or missing adapter configuration. Permanent."""


class MissingSecretError(ConfigurationError):
    """A required secret environment variable is unset.

    The message names the variable; it never contains any part of a value.
    """


class FingerprintMismatchError(SupermemoryAdapterError):
    """A resume was attempted against state created with a different
    dataset, approach, or configuration. Permanent until config changes."""


class PlanValidationError(SupermemoryAdapterError):
    """An approach produced an invalid or non-deterministic document plan."""


class SplitterError(SupermemoryAdapterError):
    """Lossless splitting failed its exact-reassembly verification."""


class CheckpointError(SupermemoryAdapterError):
    """Checkpoint database invariant violation."""


class RetryableAPIError(SupermemoryAdapterError):
    """A transient remote failure that may be retried with backoff."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


class PermanentAPIError(SupermemoryAdapterError):
    """A remote failure that will not succeed on retry with the same input."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RetryBudgetExhaustedError(SupermemoryAdapterError):
    """The configured attempt limit was reached.

    The run stops cleanly; the failure remains resumable because every attempt
    was checkpointed.
    """

    def __init__(self, message: str, *, last_error: BaseException | None = None) -> None:
        super().__init__(message)
        self.last_error = last_error


class ReadinessTimeoutError(SupermemoryAdapterError):
    """A document did not reach a terminal remote status within the
    configured indexing timeout. Resumable."""


class IngestionFailedError(SupermemoryAdapterError):
    """One or more documents failed permanently during ingestion."""


class QueryFailedError(SupermemoryAdapterError):
    """A search request failed after exhausting its retry budget."""


def classify_http_status(status_code: int) -> str:
    """Classify an HTTP status as 'retryable' or 'permanent'."""
    if status_code in RETRYABLE_HTTP_STATUSES:
        return "retryable"
    if status_code in PERMANENT_HTTP_STATUSES:
        return "permanent"
    if 500 <= status_code <= 599:
        return "retryable"
    return "permanent"
