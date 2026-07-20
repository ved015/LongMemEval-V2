"""Checkpointed, dependency-aware, bounded-concurrency ingestion.

Implements plan sections 10–16: crash-safe upload/poll transitions, worker
leases, deterministic ``customId`` idempotency, causal-key metadata filters
for document-to-document memory extraction scoping, reconciliation on resume,
adaptive backpressure (via the shared request limiter inside the client), and
a final barrier that guarantees every planned document is remotely ready
before any benchmark query runs.
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .checkpoint import CheckpointStore
from .client import SupermemoryClient
from .concurrency import StopFlag
from .config import (
    RunIdentity,
    SupermemoryAdapterConfig,
    current_repo_commit,
    custom_id_for_part,
)
from .errors import (
    CheckpointError,
    FingerprintMismatchError,
    IngestionFailedError,
    PermanentAPIError,
    ReadinessTimeoutError,
    RetryBudgetExhaustedError,
)
from .manifests import utc_now_iso
from .splitter import PhysicalPlan

BENCHMARK_NAME = "longmemeval-v2"
DOCUMENT_TERMINAL_DONE = "done"
DOCUMENT_TERMINAL_FAILED = "failed"
RECONCILE_BATCH_SIZE = 50


@dataclass(frozen=True)
class RunContext:
    identity: RunIdentity
    run_id: str
    tier: str
    domain: str
    approach_name: str
    approach_version: int
    approach_source_hash: str


ProgressCallback = Callable[[dict[str, Any]], None]


class IngestionEngine:
    def __init__(
        self,
        *,
        store: CheckpointStore,
        client: SupermemoryClient,
        config: SupermemoryAdapterConfig,
        run_context: RunContext,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.client = client
        self.config = config
        self.run_context = run_context
        self._sleep = sleeper
        self._clock = clock
        self._plans: dict[str, PhysicalPlan] = {}
        self._trajectory_orders: dict[str, int] = {}
        self.stop_flag = StopFlag()

    # ------------------------------------------------------------------
    # Run identity

    def ensure_run(self, *, config_payload: dict[str, Any]) -> dict[str, Any]:
        """Create the run row or validate an existing one for resume."""
        identity = self.run_context.identity
        existing = self.store.get_single_run()
        if existing is not None:
            if existing["run_fingerprint"] != identity.run_fingerprint:
                raise FingerprintMismatchError(
                    "Refusing to resume: the recomputed run fingerprint does not "
                    "match this workspace's checkpoint.\n"
                    f"  stored:     {existing['run_fingerprint']}\n"
                    f"  recomputed: {identity.run_fingerprint}\n"
                    "The dataset, approach, or configuration changed. Use a new "
                    "output directory (new run) instead of mutating this one."
                )
            if existing["container_tag"] != identity.container_tag:
                raise FingerprintMismatchError(
                    "Refusing to resume: container tag mismatch "
                    f"({existing['container_tag']} vs {identity.container_tag})"
                )
            if not self.config.resume:
                raise FingerprintMismatchError(
                    "This workspace already contains a run and resume is disabled. "
                    "Enable resume or use a fresh output directory."
                )
            return existing
        if self.config.force_new_run:
            self.store.record_event(
                "force_new_run", details={"container_tag": identity.container_tag}
            )
        self.store.create_run(
            {
                "run_id": self.run_context.run_id,
                "run_fingerprint": identity.run_fingerprint,
                "adapter_schema_version": self.config.adapter_schema_version,
                "approach_name": self.run_context.approach_name,
                "approach_version": self.run_context.approach_version,
                "approach_source_hash": self.run_context.approach_source_hash,
                "upstream_commit": identity.payload.get("upstream_commit", ""),
                # Provenance: always the actual commit, even when the
                # fingerprint itself does not pin it.
                "repo_commit": current_repo_commit(),
                "dataset_revision": self.config.dataset_revision,
                "tier": self.run_context.tier,
                "domain": self.run_context.domain,
                "haystack_hash": identity.haystack_hash,
                "container_tag": identity.container_tag,
                "config": config_payload,
                "status": "ingesting",
            }
        )
        self.store.record_event(
            "run_created",
            entity_type="run",
            entity_id=self.run_context.run_id,
            details={
                "container_tag": identity.container_tag,
                "run_fingerprint": identity.run_fingerprint,
            },
        )
        return self.store.get_single_run() or {}

    # ------------------------------------------------------------------
    # Planning registration

    def register_trajectory(
        self,
        *,
        physical_plan: PhysicalPlan,
        trajectory_order: int,
        content_hash: str,
    ) -> None:
        """Record checkpoint rows for one planned trajectory."""
        trajectory_id = physical_plan.trajectory_id
        self._plans[trajectory_id] = physical_plan
        self._trajectory_orders[trajectory_id] = trajectory_order
        self.store.upsert_trajectory(
            trajectory_id=trajectory_id,
            trajectory_order=trajectory_order,
            content_hash=content_hash,
            plan_hash=physical_plan.plan_hash,
            document_count=physical_plan.logical_document_count,
            part_count=len(physical_plan.parts),
        )
        run_fp = self.run_context.identity.run_fingerprint
        rows = []
        for part in physical_plan.parts:
            rows.append(
                {
                    "document_key": custom_id_for_part(
                        run_fingerprint=run_fp,
                        trajectory_id=trajectory_id,
                        document_ordinal=part.document_ordinal,
                        part_index=part.part_index,
                    ),
                    "trajectory_id": trajectory_id,
                    "logical_document_id": part.logical_document_id,
                    "document_type": part.document_type,
                    "state_index": part.state_index,
                    "step": part.step,
                    "document_ordinal": part.document_ordinal,
                    "part_index": part.part_index,
                    "part_count": part.part_count,
                    "content_hash": part.content_hash,
                    "causal_key": part.causal_key,
                    "previous_causal_keys": list(part.previous_causal_keys),
                    "depends_on": list(part.depends_on_ordinals),
                    "allow_parallel_upload": part.allow_parallel_upload,
                    "screenshot_path": part.screenshot_path,
                }
            )
        self.store.upsert_planned_documents(rows)

    # ------------------------------------------------------------------
    # Metadata / filters

    def _part_metadata(self, part: Any) -> dict[str, Any]:
        identity = self.run_context.identity
        metadata: dict[str, Any] = dict(part.approach_metadata)
        metadata.update(
            {
                "benchmark": BENCHMARK_NAME,
                "adapterSchemaVersion": self.config.adapter_schema_version,
                "runFingerprint": identity.run_fingerprint,
                "tier": self.run_context.tier,
                "domain": self.run_context.domain,
                "haystackHash": identity.haystack_hash,
                "trajectoryId": part.trajectory_id,
                "trajectoryOrder": self._trajectory_orders.get(part.trajectory_id, -1),
                "documentType": part.document_type,
                "documentOrdinal": part.document_ordinal,
                "partIndex": part.part_index,
                "partCount": part.part_count,
                "contentHash": part.content_hash,
                "causalKey": part.causal_key,
                "logicalDocumentId": part.logical_document_id,
            }
        )
        if part.state_index is not None:
            metadata["stateIndex"] = part.state_index
        if part.step is not None:
            metadata["step"] = part.step
        if part.previous_causal_keys:
            if len(part.previous_causal_keys) == 1:
                metadata["previousCausalKey"] = part.previous_causal_keys[0]
            else:
                metadata["previousCausalKey"] = list(part.previous_causal_keys)
        if part.screenshot_path:
            metadata["screenshotPath"] = str(part.screenshot_path)[:1024]
        plan = self._plans.get(part.trajectory_id)
        if plan is not None and plan.context_from_previous_trajectory:
            previous_trajectory_id = self._previous_trajectory_id(part.trajectory_id)
            if previous_trajectory_id is not None:
                metadata["previousTrajectoryId"] = previous_trajectory_id
        return metadata

    def _previous_trajectory_id(self, trajectory_id: str) -> str | None:
        ordered = sorted(self._trajectory_orders.items(), key=lambda item: item[1])
        ids = [candidate_id for candidate_id, _ in ordered]
        try:
            index = ids.index(trajectory_id)
        except ValueError as exc:
            raise CheckpointError(
                f"Trajectory {trajectory_id} is not registered in this run"
            ) from exc
        return ids[index - 1] if index > 0 else None

    def _part_filter(self, part: Any) -> dict[str, Any] | None:
        """Ingestion-time memory-extraction scope (plan section 10)."""
        identity = self.run_context.identity
        physical_plan = self._plans.get(part.trajectory_id)
        if physical_plan is not None and physical_plan.context_from_previous_trajectory:
            previous_trajectory_id = self._previous_trajectory_id(part.trajectory_id)
            if previous_trajectory_id is not None:
                return {
                    "runFingerprint": identity.run_fingerprint,
                    "trajectoryId": previous_trajectory_id,
                }
            if self.config.root_filter_mode == "self":
                return {
                    "runFingerprint": identity.run_fingerprint,
                    "trajectoryId": part.trajectory_id,
                    "causalKey": part.causal_key,
                }
            return None
        base_scope: dict[str, Any] = {
            "runFingerprint": identity.run_fingerprint,
            "trajectoryId": part.trajectory_id,
        }
        if part.previous_causal_keys:
            if len(part.previous_causal_keys) == 1:
                previous_key = part.previous_causal_keys[0]
                scoped = {**base_scope, "causalKey": previous_key}
                if physical_plan is not None:
                    previous_part = next(
                        (
                            candidate
                            for candidate in physical_plan.parts
                            if candidate.causal_key == previous_key
                        ),
                        None,
                    )
                    if previous_part is not None and previous_part.state_index is not None:
                        scoped["stateIndex"] = previous_part.state_index
                return scoped
            if not self.config.allow_multi_predecessor:
                raise CheckpointError(
                    f"Part {part.causal_key} declares multiple predecessors but "
                    "allow_multi_predecessor is false"
                )
            return {
                **base_scope,
                "causalKey": list(part.previous_causal_keys),
            }
        if self.config.root_filter_mode == "self":
            # Matches nothing at extraction time: the root document sees no
            # prior memories, so no cross-trajectory context can leak in.
            return {**base_scope, "causalKey": part.causal_key}
        return None

    # ------------------------------------------------------------------
    # Reconciliation (plan sections 13.1, 14)

    def reconcile_in_flight(self) -> dict[str, int]:
        """Resolve rows left in ambiguous states by a previous process."""
        ambiguous = self.store.documents_with_status(
            ("uploading", "uploaded", "indexing")
        )
        outcome = {"ready": 0, "absent": 0, "still_processing": 0, "failed": 0}
        for start in range(0, len(ambiguous), RECONCILE_BATCH_SIZE):
            batch = ambiguous[start : start + RECONCILE_BATCH_SIZE]
            remote_by_custom_id = {
                doc.get("customId"): doc
                for doc in self.client.list_documents_by_custom_ids(
                    [row["document_key"] for row in batch],
                    container_tag=self.run_context.identity.container_tag,
                )
            }
            for row in batch:
                key = row["document_key"]
                remote = remote_by_custom_id.get(key)
                if remote is None:
                    # Definitely absent remotely: the upload never landed.
                    self.store.reset_document_to_planned(key)
                    outcome["absent"] += 1
                    continue
                status = str(remote.get("status", ""))
                remote_id = str(remote.get("id") or "") or None
                if status == DOCUMENT_TERMINAL_DONE:
                    self.store.set_document_ready(
                        key,
                        remote_document_id=remote_id,
                        memory_entry_count=_memory_entry_count(remote),
                    )
                    outcome["ready"] += 1
                elif status == DOCUMENT_TERMINAL_FAILED:
                    self.store.set_document_failed(
                        key, error="remote status failed during reconciliation"
                    )
                    outcome["failed"] += 1
                else:
                    if remote_id:
                        self.store.set_document_uploaded(
                            key, remote_document_id=remote_id, http_status=None
                        )
                    outcome["still_processing"] += 1
        if ambiguous:
            self.store.record_event("reconcile", details=outcome)
        return outcome

    # ------------------------------------------------------------------
    # Main barrier

    def run_until_complete(
        self,
        *,
        progress: ProgressCallback | None = None,
        progress_interval_seconds: float = 15.0,
    ) -> dict[str, Any]:
        """Ingest every registered trajectory; return a summary.

        Blocks until all planned documents are ready, then applies the
        configured stabilization delay. Raises ``IngestionFailedError``
        listing failed work if anything failed permanently.
        """
        started = self._clock()
        self.reconcile_in_flight()
        incomplete = [
            tid for tid in self.store.incomplete_trajectory_ids() if tid in self._plans
        ]
        unknown = set(self.store.incomplete_trajectory_ids()) - set(self._plans)
        if unknown:
            raise CheckpointError(
                "Checkpoint contains trajectories that were not registered in "
                f"this process: {sorted(unknown)[:5]}... Re-run inserts first."
            )
        self.store.record_event(
            "ingestion_started",
            details={
                "incomplete_trajectories": len(incomplete),
                "total_trajectories": len(self._plans),
            },
        )
        errors: list[str] = []
        trajectory_chained = any(
            self._plans[trajectory_id].context_from_previous_trajectory
            for trajectory_id in incomplete
        )
        if trajectory_chained:
            if not all(
                self._plans[trajectory_id].context_from_previous_trajectory
                for trajectory_id in self._plans
            ):
                raise CheckpointError(
                    "A run cannot mix predecessor-trajectory and independent "
                    "trajectory scheduling policies"
                )
            for trajectory_id in sorted(
                incomplete, key=lambda item: self._trajectory_orders[item]
            ):
                try:
                    self._process_trajectory(trajectory_id)
                except (KeyboardInterrupt, SystemExit):
                    self.stop_flag.set()
                    self.store.record_event(
                        "ingestion_interrupted",
                        details={"pending_trajectories": len(incomplete)},
                    )
                    raise
                except BaseException as exc:
                    errors.append(f"{trajectory_id}: {exc}")
                    break
                if progress:
                    progress(self.progress_snapshot(elapsed=self._clock() - started))
        elif incomplete:
            max_workers = min(self.config.trajectory_concurrency, len(incomplete))
            with ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="sm-traj"
            ) as executor:
                futures: dict[Future, str] = {
                    executor.submit(self._process_trajectory, tid): tid
                    for tid in incomplete
                }
                last_progress = 0.0
                pending = set(futures)
                try:
                    while pending:
                        done, pending = wait(
                            pending, timeout=1.0, return_when=FIRST_COMPLETED
                        )
                        for future in done:
                            tid = futures[future]
                            exc = future.exception()
                            if exc is not None:
                                if isinstance(exc, KeyboardInterrupt):
                                    raise exc
                                errors.append(f"{tid}: {exc}")
                        now = self._clock()
                        if progress and now - last_progress >= progress_interval_seconds:
                            last_progress = now
                            progress(self.progress_snapshot(elapsed=now - started))
                except (KeyboardInterrupt, SystemExit):
                    self.stop_flag.set()
                    for future in pending:
                        future.cancel()
                    self.store.record_event(
                        "ingestion_interrupted",
                        details={"pending_trajectories": len(pending)},
                    )
                    raise
        if errors:
            raise IngestionFailedError(
                "Ingestion failed for "
                f"{len(errors)} trajectories: {errors[:5]}"
                + ("..." if len(errors) > 5 else "")
            )
        not_ready = self.store.documents_with_status(
            ("planned", "uploading", "uploaded", "indexing", "failed")
        )
        if not_ready:
            raise IngestionFailedError(
                f"{len(not_ready)} documents are not ready after the barrier; "
                f"first: {not_ready[0]['document_key']} "
                f"status={not_ready[0]['status']}"
            )
        if self.config.stabilization_seconds > 0:
            self._sleep(self.config.stabilization_seconds)
        elapsed = self._clock() - started
        summary = {
            "completed_at": utc_now_iso(),
            "elapsed_seconds": elapsed,
            "counters": self.store.counters(),
            "api_request_count": self.client.request_count,
            "request_limiter": self.client.limiter_snapshot,
        }
        self.store.record_event("ingestion_completed", details={"elapsed_seconds": elapsed})
        self.store.update_run_status(self.run_context.run_id, "ingested")
        return summary

    def progress_snapshot(self, *, elapsed: float | None = None) -> dict[str, Any]:
        counters = self.store.counters()
        return {
            "run_id": self.run_context.run_id,
            "container_tag": self.run_context.identity.container_tag,
            "elapsed_seconds": elapsed,
            **counters,
        }

    # ------------------------------------------------------------------
    # Trajectory worker

    def _process_trajectory(self, trajectory_id: str) -> None:
        self.stop_flag.raise_if_set()
        plan = self._plans[trajectory_id]
        worker_id = f"{self.store.worker_process_id}:{trajectory_id}"
        if not self.store.claim_trajectory(trajectory_id, worker_id=worker_id):
            raise CheckpointError(
                f"Could not claim trajectory {trajectory_id} (held lease?)"
            )
        try:
            rows = {
                (row["document_ordinal"], row["part_index"]): row
                for row in self.store.documents_for_trajectory(trajectory_id)
            }
            parts_by_key = {
                (part.document_ordinal, part.part_index): part for part in plan.parts
            }
            if set(rows) != set(parts_by_key):
                raise CheckpointError(
                    f"Trajectory {trajectory_id}: checkpoint rows do not match the "
                    "registered plan"
                )
            ready_keys = {
                row["causal_key"]
                for row in rows.values()
                if row["status"] == "ready"
            }
            pending = sorted(
                (coord for coord, row in rows.items() if row["status"] != "ready"),
            )
            doc_pool_size = self.config.document_concurrency_per_trajectory
            if plan.batch_upload:
                self._process_trajectory_batch(rows, parts_by_key, pending)
            elif doc_pool_size <= 1:
                for coord in pending:
                    self.stop_flag.raise_if_set()
                    self._process_part(rows[coord], parts_by_key[coord])
                    ready_keys.add(parts_by_key[coord].causal_key)
                    self.store.renew_trajectory_lease(
                        trajectory_id, worker_id=worker_id
                    )
            else:
                self._process_parts_with_pool(
                    trajectory_id,
                    worker_id,
                    rows,
                    parts_by_key,
                    pending,
                    ready_keys,
                    doc_pool_size,
                )
            if self.config.record_memory_counts:
                self._record_memory_counts(trajectory_id)
            self.store.finish_trajectory(trajectory_id, status="completed")
            self.store.record_event(
                "trajectory_completed",
                entity_type="trajectory",
                entity_id=trajectory_id,
            )
        except (KeyboardInterrupt, SystemExit):
            self.store.finish_trajectory(
                trajectory_id, status="pending", error="interrupted"
            )
            raise
        except BaseException as exc:
            self.store.finish_trajectory(
                trajectory_id, status="failed", error=str(exc)[:2000]
            )
            raise

    def _process_trajectory_batch(
        self,
        rows: dict[tuple[int, int], dict[str, Any]],
        parts_by_key: dict[tuple[int, int], Any],
        pending: list[tuple[int, int]],
    ) -> None:
        """Upload all unfinished parts in one V3 batch, then wait as a barrier."""
        to_upload: list[tuple[Mapping[str, Any], Any]] = []
        for coord in pending:
            row = rows[coord]
            part = parts_by_key[coord]
            document_key = row["document_key"]
            current = self._current_status(document_key)
            if current in ("uploading", "uploaded", "indexing", "failed"):
                current = self._reconcile_single(document_key)
            if current == "failed":
                self._retry_remote_failure(document_key, part)
                current = "planned"
            if current == "planned":
                to_upload.append((row, part))

        if to_upload:
            self._upload_parts_batch(to_upload)
        unfinished = [
            (rows[coord], parts_by_key[coord])
            for coord in pending
            if self._current_status(rows[coord]["document_key"]) != "ready"
        ]
        if unfinished:
            self._poll_batch_until_ready(unfinished)

    def _upload_parts_batch(
        self, items: list[tuple[Mapping[str, Any], Any]]
    ) -> None:
        prepared: list[tuple[str, Any]] = []
        request_documents: list[dict[str, Any]] = []
        for row, part in items:
            document_key = str(row["document_key"])
            attempts = self.store.mark_document_uploading(
                document_key, worker_id=self.store.worker_process_id
            )
            if attempts > self.config.max_upload_attempts:
                self.store.set_document_failed(
                    document_key,
                    error=(
                        "exceeded max_upload_attempts="
                        f"{self.config.max_upload_attempts}"
                    ),
                )
                raise IngestionFailedError(
                    f"Document {document_key} exceeded max upload attempts"
                )
            document: dict[str, Any] = {
                "content": part.content,
                "customId": document_key,
                "metadata": self._part_metadata(part),
            }
            filter_by_metadata = self._part_filter(part)
            if filter_by_metadata:
                document["filterByMetadata"] = filter_by_metadata
            prepared.append((document_key, part))
            request_documents.append(document)

        try:
            response = self.client.add_documents_batch(
                documents=request_documents,
                container_tag=self.run_context.identity.container_tag,
                dreaming=self.config.dreaming,
                max_attempts=self.config.max_upload_attempts,
            )
        except PermanentAPIError as exc:
            status_code = getattr(exc, "status_code", None)
            for document_key, _ in prepared:
                self.store.set_document_failed(
                    document_key, error=str(exc), http_status=status_code
                )
            raise
        except RetryBudgetExhaustedError:
            # Any subset of the batch may have landed. Leave every row in the
            # ambiguous uploading state so resume reconciles by customId.
            raise

        results = response.get("results")
        if not isinstance(results, list) or len(results) != len(prepared):
            raise RetryBudgetExhaustedError(
                "Batch upload returned an ambiguous result count; resume will "
                "reconcile every deterministic customId"
            )
        failures: list[str] = []
        for (document_key, _), result in zip(prepared, results, strict=True):
            if not isinstance(result, Mapping):
                failures.append(f"{document_key}: malformed batch result")
                self.store.set_document_failed(
                    document_key, error="malformed batch result"
                )
                continue
            remote_id = str(result.get("id") or "")
            status = str(result.get("status") or "")
            if not remote_id or status in {"error", "failed"}:
                error = str(result.get("error") or f"batch status {status!r}")
                failures.append(f"{document_key}: {error}")
                self.store.set_document_failed(document_key, error=error)
                continue
            self.store.set_document_uploaded(
                document_key, remote_document_id=remote_id, http_status=200
            )
        self.store.record_event(
            "trajectory_batch_uploaded",
            entity_type="trajectory",
            entity_id=prepared[0][1].trajectory_id,
            details={
                "documents": len(prepared),
                "failed": len(failures),
                "dreaming": self.config.dreaming,
            },
        )
        if failures:
            raise IngestionFailedError(
                f"Batch upload had {len(failures)} failed documents: {failures[:3]}"
            )

    def _poll_batch_until_ready(
        self, items: list[tuple[Mapping[str, Any], Any]]
    ) -> None:
        pending = {
            str(row["document_key"]): part for row, part in items
        }
        deadline = self._clock() + self.config.indexing_timeout_seconds
        interval = self.config.poll_interval_seconds
        while pending:
            self.stop_flag.raise_if_set()
            remote_documents = self.client.list_documents_by_custom_ids(
                list(pending),
                container_tag=self.run_context.identity.container_tag,
            )
            remote_by_custom_id = {
                str(document.get("customId")): document
                for document in remote_documents
                if document.get("customId")
            }
            failed: list[str] = []
            for document_key in list(pending):
                remote = remote_by_custom_id.get(document_key)
                if remote is None:
                    continue
                status = str(remote.get("status") or "")
                if status == DOCUMENT_TERMINAL_DONE:
                    self.store.set_document_ready(
                        document_key,
                        remote_document_id=str(remote.get("id") or "") or None,
                        memory_entry_count=_memory_entry_count(remote),
                    )
                    pending.pop(document_key)
                elif status == DOCUMENT_TERMINAL_FAILED:
                    self.store.set_document_failed(
                        document_key, error="remote processing status failed"
                    )
                    failed.append(document_key)
                else:
                    self.store.set_document_indexing(document_key)
            if failed:
                raise IngestionFailedError(
                    f"{len(failed)} documents failed while processing the batch: "
                    f"{failed[:3]}"
                )
            if not pending:
                return
            if self._clock() >= deadline:
                raise ReadinessTimeoutError(
                    f"{len(pending)} batch documents were not ready after "
                    f"{self.config.indexing_timeout_seconds}s"
                )
            self._sleep(interval)
            interval = min(interval * 1.5, self.config.poll_interval_max_seconds)

    def _process_parts_with_pool(
        self,
        trajectory_id: str,
        worker_id: str,
        rows: dict[tuple[int, int], dict[str, Any]],
        parts_by_key: dict[tuple[int, int], Any],
        pending: list[tuple[int, int]],
        ready_keys: set[str],
        pool_size: int,
    ) -> None:
        """Dependency-aware scheduling with an explicit-parallel document pool.

        Only parts whose approach explicitly declared ``allow_parallel_upload``
        run concurrently; everything else is processed serially in ordinal
        order (plan section 11.3: independence is never inferred).
        """
        pending_set = set(pending)
        with ThreadPoolExecutor(
            max_workers=pool_size, thread_name_prefix=f"sm-doc-{trajectory_id[:8]}"
        ) as pool:
            in_flight: dict[Future, tuple[int, int]] = {}
            while pending_set or in_flight:
                self.stop_flag.raise_if_set()
                eligible = sorted(
                    coord
                    for coord in pending_set
                    if all(
                        key in ready_keys
                        for key in parts_by_key[coord].previous_causal_keys
                    )
                )
                progressed = False
                for coord in eligible:
                    part = parts_by_key[coord]
                    if part.allow_parallel_upload and len(in_flight) < pool_size:
                        pending_set.discard(coord)
                        in_flight[
                            pool.submit(self._process_part, rows[coord], part)
                        ] = coord
                        progressed = True
                serial_eligible = [
                    coord
                    for coord in eligible
                    if coord in pending_set
                    and not parts_by_key[coord].allow_parallel_upload
                ]
                if serial_eligible and not in_flight:
                    coord = serial_eligible[0]
                    pending_set.discard(coord)
                    self._process_part(rows[coord], parts_by_key[coord])
                    ready_keys.add(parts_by_key[coord].causal_key)
                    progressed = True
                if in_flight:
                    done, _ = wait(
                        set(in_flight), timeout=1.0, return_when=FIRST_COMPLETED
                    )
                    for future in done:
                        coord = in_flight.pop(future)
                        exc = future.exception()
                        if exc is not None:
                            raise exc
                        ready_keys.add(parts_by_key[coord].causal_key)
                        progressed = True
                elif not progressed and pending_set:
                    raise CheckpointError(
                        f"Trajectory {trajectory_id}: dependency deadlock among "
                        f"{sorted(pending_set)[:5]}"
                    )
                self.store.renew_trajectory_lease(trajectory_id, worker_id=worker_id)

    # ------------------------------------------------------------------
    # Part processing (plan section 13 state machine)

    def _process_part(self, row: Mapping[str, Any], part: Any) -> None:
        document_key = row["document_key"]
        current = self._current_status(document_key)
        if current == "ready":
            return
        if current in ("uploading", "uploaded", "indexing"):
            current = self._reconcile_single(document_key)
            if current == "ready":
                return
        if current == "failed":
            # A local ``failed`` row is not proof that the POST failed
            # remotely. Reconcile by deterministic customId before deleting
            # anything; only an explicit remote terminal failure is eligible
            # for delete + fresh upload.
            current = self._reconcile_single(document_key)
            if current == "ready":
                return
            if current == "failed":
                self._retry_remote_failure(document_key, part)
                current = "planned"
        if current == "planned":
            self._upload_part(document_key, part)
        self._poll_until_ready(document_key, part)

    def _current_status(self, document_key: str) -> str:
        row = self.store.get_document_row(document_key)
        if row is None:
            raise CheckpointError(f"Unknown document key {document_key}")
        return str(row["status"])

    def _reconcile_single(self, document_key: str) -> str:
        remote = self.client.get_document(document_key)
        if remote is None:
            self.store.reset_document_to_planned(document_key)
            return "planned"
        status = str(remote.get("status", ""))
        remote_id = str(remote.get("id") or "") or None
        if status == DOCUMENT_TERMINAL_DONE:
            self.store.set_document_ready(document_key, remote_document_id=remote_id)
            return "ready"
        if status == DOCUMENT_TERMINAL_FAILED:
            self.store.set_document_failed(
                document_key, error="remote status failed (reconcile)"
            )
            return "failed"
        if remote_id:
            self.store.set_document_uploaded(
                document_key, remote_document_id=remote_id, http_status=None
            )
        return "uploaded"

    def _retry_remote_failure(self, document_key: str, part: Any) -> None:
        """A remotely failed document is deleted and re-uploaded fresh."""
        row = self.store.get_document_row(document_key)
        attempts = int(row["upload_attempts"]) if row else 0
        if attempts >= self.config.max_upload_attempts:
            raise IngestionFailedError(
                f"Document {document_key} failed remotely and exhausted "
                f"{attempts} upload attempts"
            )
        self.client.delete_document(document_key)
        self.store.reset_document_to_planned(document_key)
        self.store.record_event(
            "remote_failure_retry",
            entity_type="document",
            entity_id=document_key,
            details={"attempts_so_far": attempts},
        )

    def _upload_part(self, document_key: str, part: Any) -> None:
        attempts = self.store.mark_document_uploading(
            document_key, worker_id=self.store.worker_process_id
        )
        if attempts > self.config.max_upload_attempts:
            self.store.set_document_failed(
                document_key,
                error=f"exceeded max_upload_attempts={self.config.max_upload_attempts}",
            )
            raise IngestionFailedError(
                f"Document {document_key} exceeded max upload attempts"
            )
        try:
            response = self.client.add_document(
                content=part.content,
                container_tag=self.run_context.identity.container_tag,
                custom_id=document_key,
                metadata=self._part_metadata(part),
                filter_by_metadata=self._part_filter(part),
                dreaming=self.config.dreaming,
                max_attempts=self.config.max_upload_attempts,
            )
        except PermanentAPIError as exc:
            status_code = getattr(exc, "status_code", None)
            self.store.set_document_failed(
                document_key, error=str(exc), http_status=status_code
            )
            raise
        except RetryBudgetExhaustedError:
            # The POST may have landed even though every response was lost.
            # Keep the durable state as ``uploading`` so the next resume first
            # reconciles by customId instead of deleting or re-uploading.
            raise
        remote_id = str(response.get("id"))
        self.store.set_document_uploaded(
            document_key, remote_document_id=remote_id, http_status=200
        )

    def _poll_until_ready(self, document_key: str, part: Any) -> None:
        deadline = self._clock() + self.config.indexing_timeout_seconds
        interval = self.config.poll_interval_seconds
        while True:
            self.stop_flag.raise_if_set()
            remote = self.client.get_document(document_key)
            if remote is None:
                # Vanished between upload and poll: force a clean retry.
                self.store.reset_document_to_planned(document_key)
                raise ReadinessTimeoutError(
                    f"Document {document_key} disappeared while polling; "
                    "reset to planned for resume"
                )
            status = str(remote.get("status", ""))
            if status == DOCUMENT_TERMINAL_DONE:
                self.store.set_document_ready(
                    document_key,
                    remote_document_id=str(remote.get("id") or "") or None,
                    memory_entry_count=_memory_entry_count(remote),
                )
                return
            if status == DOCUMENT_TERMINAL_FAILED:
                self.store.set_document_failed(
                    document_key, error="remote processing status failed"
                )
                self._retry_remote_failure(document_key, part)
                self._upload_part(document_key, part)
                deadline = self._clock() + self.config.indexing_timeout_seconds
                interval = self.config.poll_interval_seconds
                continue
            self.store.set_document_indexing(document_key)
            if self._clock() >= deadline:
                raise ReadinessTimeoutError(
                    f"Document {document_key} still {status!r} after "
                    f"{self.config.indexing_timeout_seconds}s indexing timeout"
                )
            self._sleep(interval)
            interval = min(interval * 1.5, self.config.poll_interval_max_seconds)

    # ------------------------------------------------------------------

    def _record_memory_counts(self, trajectory_id: str) -> None:
        rows = self.store.documents_for_trajectory(trajectory_id)
        keys = [row["document_key"] for row in rows]
        for start in range(0, len(keys), RECONCILE_BATCH_SIZE):
            batch = keys[start : start + RECONCILE_BATCH_SIZE]
            try:
                remote_docs = self.client.list_documents_by_custom_ids(
                    batch, container_tag=self.run_context.identity.container_tag
                )
            except Exception:
                return  # diagnostics only; never fail the run for this
            for doc in remote_docs:
                custom_id = doc.get("customId")
                count = _memory_entry_count(doc)
                if isinstance(custom_id, str) and count is not None:
                    self.store.set_document_memory_count(custom_id, count)


def _memory_entry_count(remote_doc: Mapping[str, Any]) -> int | None:
    for field in ("memoryEntries", "memory_entries", "memories"):
        value = remote_doc.get(field)
        if isinstance(value, list):
            return len(value)
    return None
