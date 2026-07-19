"""V4 hybrid search, raw query artifacts, and result normalization.

Plan section 17: one measured V4 search per question, the complete raw
response saved before normalization, deterministic conversion of memories and
chunks into ordered evidence, and query caching keyed by the question and
search-config fingerprint (section 19.2). Query latency is measured around
the remote search call only; cached resumes return the original duration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .checkpoint import CheckpointStore
from .client import SupermemoryClient
from .config import RunIdentity, SupermemoryAdapterConfig, query_fingerprint
from .errors import QueryFailedError
from .manifests import (
    atomic_write_json,
    file_sha256,
    read_json_or_none,
    redact,
    sha256_hex,
    utc_now_iso,
)

ScreenshotResolver = Callable[[str], str | None]


@dataclass(frozen=True)
class EvidenceItem:
    """Normalized evidence from one ranked search result."""

    rank: int
    result_id: str
    memory_text: str | None
    document_summaries: tuple[str, ...]
    chunk_texts: tuple[str, ...]
    score: float | None
    trajectory_id: str | None
    state_index: int | None
    document_ids: tuple[str, ...]
    screenshot_path: str | None
    result_kind: str  # "memory" | "chunk"


@dataclass(frozen=True)
class QueryOutcome:
    context_items: list[dict[str, str]]
    duration_seconds: float
    cache_hit: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def normalize_results(
    raw_response: Mapping[str, Any],
    *,
    include_summaries: bool,
    include_chunks: bool = True,
) -> tuple[list[EvidenceItem], dict[str, Any]]:
    """Convert one raw V4 response into ordered, deduplicated evidence.

    Chunks identical by content hash are kept only at their first rank.
    Nothing is fabricated for missing fields; chunks are never discarded just
    because a memory summary exists.
    """
    results = raw_response.get("results")
    if not isinstance(results, list):
        results = []
    seen_chunk_hashes: set[str] = set()
    evidence: list[EvidenceItem] = []
    stats = {
        "result_count": len(results),
        "memory_results": 0,
        "chunk_results": 0,
        "chunks_total": 0,
        "chunks_deduplicated": 0,
        "document_summaries": 0,
    }
    for rank, result in enumerate(results):
        if not isinstance(result, dict):
            continue
        metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
        memory_text = result.get("memory")
        if not (isinstance(memory_text, str) and memory_text.strip()):
            memory_text = None
        chunk_texts: list[str] = []
        if include_chunks:
            singular_chunk = result.get("chunk")
            if isinstance(singular_chunk, str) and singular_chunk.strip():
                chunk_texts.append(singular_chunk)
            attached = result.get("chunks")
            if isinstance(attached, list):
                for chunk in attached:
                    if isinstance(chunk, dict):
                        content = chunk.get("content")
                        if isinstance(content, str) and content.strip():
                            chunk_texts.append(content)
        stats["chunks_total"] += len(chunk_texts)
        deduped_chunks: list[str] = []
        for chunk_text in chunk_texts:
            digest = sha256_hex(chunk_text)
            if digest in seen_chunk_hashes:
                stats["chunks_deduplicated"] += 1
                continue
            seen_chunk_hashes.add(digest)
            deduped_chunks.append(chunk_text)

        document_ids: list[str] = []
        document_summaries: list[str] = []
        doc_metadata: dict[str, Any] = {}
        documents = result.get("documents")
        if isinstance(documents, list):
            for doc in documents:
                if not isinstance(doc, dict):
                    continue
                doc_id = doc.get("id")
                if isinstance(doc_id, str) and doc_id:
                    document_ids.append(doc_id)
                summary = doc.get("summary")
                if include_summaries and isinstance(summary, str) and summary.strip():
                    document_summaries.append(summary)
                meta = doc.get("metadata")
                if isinstance(meta, dict) and not doc_metadata:
                    doc_metadata = meta
        stats["document_summaries"] += len(document_summaries)

        def _meta(key: str) -> Any:
            value = metadata.get(key)
            if value is None:
                value = doc_metadata.get(key)
            return value

        trajectory_id = _meta("trajectoryId")
        if not isinstance(trajectory_id, str) or not trajectory_id:
            trajectory_id = None
        state_index = _as_int(_meta("stateIndex"))
        screenshot_path = _meta("screenshotPath")
        if not isinstance(screenshot_path, str) or not screenshot_path.strip():
            screenshot_path = None
        score = result.get("similarity")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            score = None
        result_kind = "memory" if memory_text is not None else "chunk"
        stats["memory_results" if result_kind == "memory" else "chunk_results"] += 1
        if memory_text is None and not deduped_chunks and not document_summaries:
            continue
        evidence.append(
            EvidenceItem(
                rank=rank,
                result_id=str(result.get("id") or f"result-{rank}"),
                memory_text=memory_text,
                document_summaries=tuple(document_summaries),
                chunk_texts=tuple(deduped_chunks),
                score=float(score) if score is not None else None,
                trajectory_id=trajectory_id,
                state_index=state_index,
                document_ids=tuple(document_ids),
                screenshot_path=screenshot_path,
                result_kind=result_kind,
            )
        )
    stats["evidence_count"] = len(evidence)
    return evidence, stats


class SearchRunner:
    def __init__(
        self,
        *,
        client: SupermemoryClient,
        store: CheckpointStore,
        config: SupermemoryAdapterConfig,
        identity: RunIdentity,
        artifacts_dir: Path,
        screenshot_resolver: ScreenshotResolver | None = None,
    ) -> None:
        self.client = client
        self.store = store
        self.config = config
        self.identity = identity
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._resolve_screenshot = screenshot_resolver or _default_screenshot_resolver

    # ------------------------------------------------------------------

    def run(
        self,
        *,
        question_id: str,
        query_text: str,
        query_image_path: str | None = None,
    ) -> QueryOutcome:
        from .context import build_memory_context  # local import; avoids cycle

        image_hash = (
            file_sha256(Path(query_image_path))
            if query_image_path and Path(query_image_path).exists()
            else None
        )
        fingerprint = query_fingerprint(
            self.config,
            container_tag_value=self.identity.container_tag,
            run_fingerprint=self.identity.run_fingerprint,
            query_text=query_text,
            query_image_hash=image_hash,
        )
        cached = self._load_cached(question_id, fingerprint)
        if cached is not None:
            return cached

        self.store.start_query(
            question_id=question_id,
            query_fingerprint=fingerprint,
            query_text_hash=sha256_hex(query_text),
            question_image_hash=image_hash,
        )
        include = {
            "summaries": self.config.include_summaries,
            "documents": self.config.include_documents,
            "relatedMemories": self.config.include_related_memories,
        }
        request_params = {
            "endpoint": "/v4/search",
            "containerTag": self.identity.container_tag,
            "limit": self.config.search_limit,
            "threshold": self.config.search_threshold,
            "searchMode": self.config.search_mode,
            "rerank": self.config.rerank,
            "rewriteQuery": self.config.rewrite_query,
            "include": include,
            # V4 search does not accept image queries; the official harness
            # still sends the question image to the reader (plan section 6.2).
            "query_image_used_for_search": False,
        }
        started_at = utc_now_iso()
        start = time.perf_counter()
        try:
            raw_response = self.client.search_v4(
                q=query_text,
                container_tag=self.identity.container_tag,
                limit=self.config.search_limit,
                threshold=self.config.search_threshold,
                search_mode=self.config.search_mode,
                rerank=self.config.rerank,
                rewrite_query=self.config.rewrite_query,
                include=include,
                timeout_seconds=self.config.search_timeout_seconds,
                max_attempts=self.config.max_search_attempts,
            )
        except Exception as exc:
            self.store.fail_query(question_id=question_id, error=str(exc))
            raise QueryFailedError(
                f"Search failed for question {question_id}: {exc}"
            ) from exc
        duration_seconds = time.perf_counter() - start

        raw_path = self.artifacts_dir / f"{question_id}.raw.json"
        normalized_path = self.artifacts_dir / f"{question_id}.normalized.json"
        evidence, stats = normalize_results(
            raw_response,
            include_summaries=self.config.include_summaries,
            include_chunks=self.config.include_chunks,
        )
        context_items, image_stats = build_memory_context(
            evidence,
            include_images=self.config.include_retrieved_state_images,
            screenshot_resolver=self._resolve_screenshot,
        )
        artifact = {
            "question_id": question_id,
            "query_fingerprint": fingerprint,
            "query_text_sha256": sha256_hex(query_text),
            "question_image_hash": image_hash,
            "container_tag": self.identity.container_tag,
            "run_fingerprint": self.identity.run_fingerprint,
            "request_params": redact(request_params),
            "started_at_utc": started_at,
            "duration_seconds": duration_seconds,
            "raw_response": redact(raw_response),
            "normalization_stats": {**stats, **image_stats},
        }
        atomic_write_json(raw_path, artifact)
        atomic_write_json(
            normalized_path,
            {
                "question_id": question_id,
                "query_fingerprint": fingerprint,
                "duration_seconds": duration_seconds,
                "context_items": context_items,
                "evidence_provenance": [
                    {
                        "rank": item.rank,
                        "result_id": item.result_id,
                        "result_kind": item.result_kind,
                        "score": item.score,
                        "trajectory_id": item.trajectory_id,
                        "state_index": item.state_index,
                        "document_ids": list(item.document_ids),
                        "screenshot_path": item.screenshot_path,
                    }
                    for item in evidence
                ],
            },
        )
        text_count = sum(1 for item in context_items if item["type"] == "text")
        image_count = sum(1 for item in context_items if item["type"] == "image")
        self.store.complete_query(
            question_id=question_id,
            duration_ms=duration_seconds * 1000.0,
            raw_response_path=str(raw_path),
            normalized_context_path=str(normalized_path),
            result_count=stats["result_count"],
            text_item_count=text_count,
            image_item_count=image_count,
        )
        return QueryOutcome(
            context_items=context_items,
            duration_seconds=duration_seconds,
            cache_hit=False,
            diagnostics={
                "cache_hit": False,
                "search_duration_seconds": duration_seconds,
                **stats,
                **image_stats,
            },
        )

    # ------------------------------------------------------------------

    def _load_cached(
        self, question_id: str, fingerprint: str
    ) -> QueryOutcome | None:
        row = self.store.get_query(question_id)
        if row is None or row["status"] != "completed":
            return None
        if row["query_fingerprint"] != fingerprint:
            return None
        normalized_path = row.get("normalized_context_path")
        payload = read_json_or_none(Path(normalized_path)) if normalized_path else None
        if not isinstance(payload, dict):
            return None
        if payload.get("query_fingerprint") != fingerprint:
            return None
        items = payload.get("context_items")
        if not isinstance(items, list):
            return None
        context_items: list[dict[str, str]] = []
        for item in items:
            if (
                not isinstance(item, dict)
                or item.get("type") not in ("text", "image")
                or not isinstance(item.get("value"), str)
            ):
                return None
            if item["type"] == "image" and not Path(item["value"]).exists():
                return None
            context_items.append({"type": item["type"], "value": item["value"]})
        duration_ms = row.get("duration_ms") or 0.0
        return QueryOutcome(
            context_items=context_items,
            duration_seconds=float(duration_ms) / 1000.0,
            cache_hit=True,
            diagnostics={"cache_hit": True, "result_count": row.get("result_count")},
        )


def _default_screenshot_resolver(path_value: str) -> str | None:
    path = Path(path_value)
    if path.is_absolute() and path.exists():
        return str(path)
    return None


def make_screenshot_resolver(search_roots: list[Path]) -> ScreenshotResolver:
    """Resolve stored screenshot paths, falling back to known roots."""

    def _resolve(path_value: str) -> str | None:
        path = Path(path_value)
        if path.is_absolute() and path.exists():
            return str(path)
        for root in search_roots:
            candidate = root / path_value
            if candidate.exists():
                return str(candidate.resolve())
        return None

    return _resolve
