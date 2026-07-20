"""Typed Supermemory HTTP client (ingestion, status, search).

Endpoints pinned against the live API surface (plan section 18):

- ``POST /v3/documents``            raw document ingestion (customId upsert)
- ``POST /v3/documents/batch``      raw batch ingestion (up to 600 documents)
- ``GET  /v3/documents/{id}``       document + workflow status (id or customId)
- ``POST /v3/documents/documents/by-ids`` documents with memory entries (by customId)
- ``POST /v4/search``               V4 search (hybrid / memories)
- ``DELETE /v3/documents/{id}``     preflight cleanup only

Retry policy per plan section 15: failures are classified before retrying,
backoff is exponential with jitter, ``Retry-After`` is honored, and every
attempt is reported to the caller's event logger. The API key lives only in
this object's request headers; it is never logged, persisted, or included in
exceptions.
"""

from __future__ import annotations

import json
import random
import time
from typing import Any, Callable, Mapping, Sequence

import httpx

from .concurrency import RequestLimiter
from .errors import (
    PermanentAPIError,
    RetryableAPIError,
    RetryBudgetExhaustedError,
    body_snippet,
    classify_http_status,
)

EventLogger = Callable[[str, dict], None]

MetadataValue = str | int | float | bool | list[str]


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value.strip())
        return max(0.0, seconds)
    except ValueError:
        return None


class SupermemoryClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        limiter: RequestLimiter,
        request_timeout_seconds: float = 120.0,
        connect_timeout_seconds: float = 15.0,
        max_attempts: int = 8,
        backoff_base_seconds: float = 1.0,
        backoff_max_seconds: float = 60.0,
        event_logger: EventLogger | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._limiter = limiter
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base_seconds
        self._backoff_max = backoff_max_seconds
        self._event_logger = event_logger
        self._sleeper = sleeper
        self._rng = rng or random.Random()
        self._request_count = 0
        self._client = httpx.Client(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "lme-v2-supermemory-adapter/1",
            },
            timeout=httpx.Timeout(
                request_timeout_seconds, connect=connect_timeout_seconds
            ),
        )

    # ------------------------------------------------------------------
    # Public API

    def add_document(
        self,
        *,
        content: str,
        container_tag: str,
        custom_id: str,
        metadata: Mapping[str, MetadataValue],
        filter_by_metadata: Mapping[str, MetadataValue] | None = None,
        dreaming: str | None = None,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Upload one raw document part. Idempotent via ``custom_id``.

        Returns the parsed response body (``{"id": ..., "status": ...}``).
        """
        body: dict[str, Any] = {
            "content": content,
            "containerTag": container_tag,
            "customId": custom_id,
            "metadata": dict(metadata),
        }
        if filter_by_metadata:
            body["filterByMetadata"] = dict(filter_by_metadata)
        if dreaming:
            body["dreaming"] = dreaming
        status, payload = self._request(
            "POST",
            "/v3/documents",
            json_body=body,
            max_attempts=max_attempts,
            op="add_document",
        )
        if not isinstance(payload, dict) or not payload.get("id"):
            raise PermanentAPIError(
                f"add_document returned an unexpected body (HTTP {status}): "
                f"{body_snippet(json.dumps(payload) if payload is not None else None)}",
                status_code=status,
            )
        return payload

    def add_documents_batch(
        self,
        *,
        documents: Sequence[Mapping[str, Any]],
        container_tag: str,
        dreaming: str | None = None,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Upload one trajectory's document parts in a single request.

        Every item carries its own deterministic customId, metadata, and
        optional ingestion-context filter. The endpoint schedules processing;
        callers must still poll every returned document to terminal readiness.
        """
        if not documents:
            raise PermanentAPIError("add_documents_batch requires documents")
        body: dict[str, Any] = {
            "documents": [dict(document) for document in documents],
            "containerTag": container_tag,
        }
        if dreaming:
            body["dreaming"] = dreaming
        status, payload = self._request(
            "POST",
            "/v3/documents/batch",
            json_body=body,
            max_attempts=max_attempts,
            op="add_documents_batch",
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise PermanentAPIError(
                "add_documents_batch returned an unexpected body "
                f"(HTTP {status}): "
                f"{body_snippet(json.dumps(payload) if payload is not None else None)}",
                status_code=status,
            )
        return payload

    def get_document(self, doc_id_or_custom_id: str) -> dict[str, Any] | None:
        """Fetch one document (with workflow status). ``None`` when absent."""
        try:
            status, payload = self._request(
                "GET",
                f"/v3/documents/{doc_id_or_custom_id}",
                op="get_document",
            )
        except PermanentAPIError as exc:
            if exc.status_code == 404:
                return None
            raise
        if not isinstance(payload, dict):
            raise PermanentAPIError(
                f"get_document returned a non-object body (HTTP {status})",
                status_code=status,
            )
        return payload

    def list_documents_by_custom_ids(
        self,
        custom_ids: Sequence[str],
        *,
        container_tag: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch documents (with memory entries) by customId for
        reconciliation and zero-memory diagnostics."""
        if not custom_ids:
            return []
        body: dict[str, Any] = {"ids": list(custom_ids), "by": "customId"}
        if container_tag:
            body["containerTags"] = [container_tag]
        _, payload = self._request(
            "POST",
            "/v3/documents/documents/by-ids",
            json_body=body,
            op="list_documents_by_ids",
        )
        if isinstance(payload, dict):
            documents = payload.get("documents")
            if isinstance(documents, list):
                return [doc for doc in documents if isinstance(doc, dict)]
        return []

    def search_v4(
        self,
        *,
        q: str,
        container_tag: str,
        limit: int,
        threshold: float,
        search_mode: str,
        rerank: bool,
        rewrite_query: bool,
        include: Mapping[str, bool],
        filters: Mapping[str, Any] | None = None,
        timeout_seconds: float | None = None,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """One V4 search call. Returns the complete raw response body."""
        body: dict[str, Any] = {
            "q": q,
            "containerTag": container_tag,
            "limit": limit,
            "threshold": threshold,
            "searchMode": search_mode,
            "rerank": rerank,
            "rewriteQuery": rewrite_query,
            "include": dict(include),
        }
        if filters:
            body["filters"] = dict(filters)
        status, payload = self._request(
            "POST",
            "/v4/search",
            json_body=body,
            timeout_seconds=timeout_seconds,
            max_attempts=max_attempts,
            op="search_v4",
        )
        if not isinstance(payload, dict) or "results" not in payload:
            raise PermanentAPIError(
                f"search_v4 returned an unexpected body (HTTP {status})",
                status_code=status,
            )
        return payload

    def delete_document(self, doc_id_or_custom_id: str) -> None:
        """Delete one document (used only by preflight cleanup)."""
        try:
            self._request(
                "DELETE",
                f"/v3/documents/{doc_id_or_custom_id}",
                op="delete_document",
            )
        except PermanentAPIError as exc:
            if exc.status_code == 404:
                return
            raise

    @property
    def request_count(self) -> int:
        return self._request_count

    @property
    def limiter_snapshot(self) -> dict[str, Any]:
        """Observed request-concurrency and pressure counters for artifacts."""
        return self._limiter.snapshot()

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------------
    # Core request loop

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        timeout_seconds: float | None = None,
        max_attempts: int | None = None,
        op: str = "request",
    ) -> tuple[int, Any]:
        attempts_allowed = max_attempts or self._max_attempts
        last_error: BaseException | None = None
        for attempt in range(1, attempts_allowed + 1):
            try:
                return self._attempt_once(
                    method,
                    path,
                    json_body=json_body,
                    timeout_seconds=timeout_seconds,
                    op=op,
                    attempt=attempt,
                )
            except RetryableAPIError as exc:
                last_error = exc
                self._limiter.record_pressure(
                    reason=f"{op}:{exc.status_code or 'transport'}",
                    retry_after_seconds=exc.retry_after_seconds,
                )
                self._log(
                    "request_retry",
                    {
                        "op": op,
                        "path": path,
                        "attempt": attempt,
                        "max_attempts": attempts_allowed,
                        "status_code": exc.status_code,
                        "error": str(exc)[:300],
                    },
                )
                if attempt >= attempts_allowed:
                    break
                self._sleeper(self._backoff_delay(attempt, exc.retry_after_seconds))
        raise RetryBudgetExhaustedError(
            f"{op} {method} {path} failed after {attempts_allowed} attempts: "
            f"{last_error}",
            last_error=last_error,
        )

    def _attempt_once(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None,
        timeout_seconds: float | None,
        op: str,
        attempt: int,
    ) -> tuple[int, Any]:
        request_kwargs: dict[str, Any] = {}
        if json_body is not None:
            request_kwargs["json"] = json_body
        if timeout_seconds is not None:
            request_kwargs["timeout"] = timeout_seconds
        with self._limiter.slot():
            self._request_count += 1
            try:
                response = self._client.request(method, path, **request_kwargs)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise RetryableAPIError(
                    f"transport error during {op}: {type(exc).__name__}"
                ) from exc
        status = response.status_code
        if 200 <= status < 300:
            self._limiter.record_success()
            if not response.content:
                return status, None
            try:
                return status, response.json()
            except json.JSONDecodeError:
                return status, None
        retry_after = _parse_retry_after(response.headers.get("retry-after"))
        snippet = body_snippet(response.text)
        if classify_http_status(status) == "retryable":
            raise RetryableAPIError(
                f"HTTP {status} during {op}: {snippet}",
                status_code=status,
                retry_after_seconds=retry_after,
            )
        raise PermanentAPIError(
            f"HTTP {status} during {op}: {snippet}",
            status_code=status,
        )

    def _backoff_delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self._backoff_max)
        base = min(self._backoff_max, self._backoff_base * (2 ** (attempt - 1)))
        return base * (0.5 + self._rng.random() / 2.0)

    def _log(self, event: str, details: dict) -> None:
        if self._event_logger is not None:
            try:
                self._event_logger(event, details)
            except Exception:
                pass
