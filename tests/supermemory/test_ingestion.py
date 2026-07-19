"""Ingestion engine: idempotency, resume, dependency safety, concurrency."""

from __future__ import annotations

from pathlib import Path

import pytest

from supermemory_adapter.approaches import ApproachContext
from supermemory_adapter.checkpoint import CheckpointStore
from supermemory_adapter.config import (
    SupermemoryAdapterConfig,
    compute_run_identity,
)
from supermemory_adapter.document_plan import validate_document_plan
from supermemory_adapter.errors import (
    FingerprintMismatchError,
    IngestionFailedError,
    RetryBudgetExhaustedError,
)
from supermemory_adapter.ingestion import IngestionEngine, RunContext
from supermemory_adapter.splitter import build_physical_plan

from conftest import (
    ChainedStatesTestApproach,
    FakeSupermemoryClient,
    make_raw_trajectory,
)

from memory_modules.trajectory_store import prepare_trajectory_insert


def make_config(**overrides) -> SupermemoryAdapterConfig:
    params = {
        "approach": "test_chained_states",
        "poll_interval_seconds": 0.001,
        "poll_interval_max_seconds": 0.002,
        "trajectory_concurrency": 2,
    }
    params.update(overrides)
    return SupermemoryAdapterConfig.from_memory_params(params)


class EngineHarness:
    """Builds an engine + fake client over N synthetic trajectories."""

    def __init__(
        self,
        tmp_path: Path,
        screenshot_dir: Path,
        *,
        num_trajectories: int = 3,
        client: FakeSupermemoryClient | None = None,
        config: SupermemoryAdapterConfig | None = None,
    ) -> None:
        self.config = config or make_config()
        self.client = client or FakeSupermemoryClient()
        self.approach = ChainedStatesTestApproach()
        self.raws = [
            make_raw_trajectory(f"traj-{i:02d}", screenshot_dir=screenshot_dir)
            for i in range(num_trajectories)
        ]
        self.ordered_ids = [raw["id"] for raw in self.raws]
        self.identity = compute_run_identity(
            self.config,
            tier="small",
            domain="web",
            ordered_trajectory_ids=self.ordered_ids,
            approach_name=self.approach.name,
            approach_version=self.approach.version,
            approach_source_hash="test-source-hash",
        )
        self.db_path = tmp_path / "checkpoint.sqlite3"
        self.screenshot_dir = screenshot_dir
        self.store: CheckpointStore | None = None
        self.engine: IngestionEngine | None = None

    def open(self) -> IngestionEngine:
        self.store = CheckpointStore(self.db_path)
        run_context = RunContext(
            identity=self.identity,
            run_id="run-test",
            tier="small",
            domain="web",
            approach_name=self.approach.name,
            approach_version=self.approach.version,
            approach_source_hash="test-source-hash",
        )
        self.engine = IngestionEngine(
            store=self.store,
            client=self.client,
            config=self.config,
            run_context=run_context,
            sleeper=lambda _s: None,
        )
        self.engine.ensure_run(config_payload=self.identity.payload)
        for order, raw in enumerate(self.raws):
            prepared = prepare_trajectory_insert(
                raw, trajectories_root_dir=self.screenshot_dir
            )
            context = ApproachContext(
                trajectory_id=raw["id"],
                trajectory_order=order,
                tier="small",
                domain="web",
                simplified_trajectory=ApproachContext.freeze(dict(prepared.simplified)),
                screenshot_paths=tuple(str(p) for p in prepared.screenshot_sources),
            )
            plan = self.approach.plan(raw, context)
            validated = validate_document_plan(
                plan,
                approach=self.approach,
                trajectory=raw,
                context=context,
                config=self.config,
            )
            physical = build_physical_plan(
                validated, max_document_chars=self.config.max_document_chars
            )
            self.engine.register_trajectory(
                physical_plan=physical,
                trajectory_order=order,
                content_hash=prepared.fingerprint,
            )
        return self.engine

    def close(self) -> None:
        if self.store is not None:
            self.store.close()
            self.store = None


def test_full_ingestion_and_idempotent_rerun(tmp_path, screenshot_dir) -> None:
    harness = EngineHarness(tmp_path, screenshot_dir)
    engine = harness.open()
    summary = engine.run_until_complete()
    counts = summary["counters"]["status_counts"]
    assert counts["trajectories"] == {"completed": 3}
    assert counts["documents"] == {"ready": 9}
    uploads_first = harness.client.add_calls
    assert uploads_first == 9
    harness.close()

    # Idempotent rerun: fresh process, same fingerprint -> zero new uploads.
    engine = harness.open()
    engine.run_until_complete()
    assert harness.client.add_calls == uploads_first
    harness.close()


def test_interrupted_ingest_resumes_without_duplicates(tmp_path, screenshot_dir) -> None:
    client = FakeSupermemoryClient(fail_upload_at=5, ambiguous=False)
    harness = EngineHarness(
        tmp_path,
        screenshot_dir,
        client=client,
        config=make_config(trajectory_concurrency=1, max_upload_attempts=1),
    )
    engine = harness.open()
    with pytest.raises(Exception):
        engine.run_until_complete()
    harness.close()

    # Resume with a healthy transport: completes everything, and every stored
    # document is unique (no duplicates).
    client.fail_upload_at = None
    # Allow retries again on resume.
    harness.config = make_config(trajectory_concurrency=1)
    engine = harness.open()
    engine.run_until_complete()
    assert len(client.documents) == 9
    counts = harness.store.status_counts()
    assert counts["documents"] == {"ready": 9}
    harness.close()


def test_ambiguous_timeout_retry_creates_no_duplicate(tmp_path, screenshot_dir) -> None:
    # The server stores the document but the client sees a transport error.
    client = FakeSupermemoryClient(fail_upload_at=2, ambiguous=True)
    harness = EngineHarness(
        tmp_path,
        screenshot_dir,
        num_trajectories=1,
        client=client,
        config=make_config(trajectory_concurrency=1, max_upload_attempts=2),
    )
    engine = harness.open()
    with pytest.raises(Exception):
        engine.run_until_complete()
    harness.close()

    client.fail_upload_at = None
    engine = harness.open()
    engine.run_until_complete()
    # 3 states -> exactly 3 remote documents despite the ambiguous failure.
    assert len(client.documents) == 3
    harness.close()


def test_exhausted_ambiguous_post_is_reconciled_before_delete(
    tmp_path, screenshot_dir
) -> None:
    class ExhaustedAfterStoreClient(FakeSupermemoryClient):
        def add_document(self, **kwargs):  # noqa: ANN003,ANN201
            try:
                return super().add_document(**kwargs)
            except Exception as exc:
                raise RetryBudgetExhaustedError(
                    "simulated exhausted POST responses", last_error=exc
                ) from exc

    client = ExhaustedAfterStoreClient(fail_upload_at=2, ambiguous=True)
    harness = EngineHarness(
        tmp_path,
        screenshot_dir,
        num_trajectories=1,
        client=client,
        config=make_config(trajectory_concurrency=1, max_upload_attempts=2),
    )
    with pytest.raises(IngestionFailedError):
        harness.open().run_until_complete()
    ambiguous_rows = harness.store.documents_with_status(("uploading",))
    assert len(ambiguous_rows) == 1
    harness.close()

    client.fail_upload_at = None
    harness.open().run_until_complete()
    assert len(client.documents) == 3
    assert client.delete_calls == 0
    harness.close()


def test_no_cross_trajectory_causal_links(tmp_path, screenshot_dir) -> None:
    harness = EngineHarness(
        tmp_path, screenshot_dir, config=make_config(trajectory_concurrency=3)
    )
    engine = harness.open()
    engine.run_until_complete()
    for custom_id, doc in harness.client.documents.items():
        metadata = doc["metadata"]
        trajectory_id = metadata["trajectoryId"]
        assert metadata["causalKey"].startswith(f"{trajectory_id}:")
        filter_by = doc["filter_by_metadata"]
        assert filter_by is not None  # root_filter_mode=self => always scoped
        filter_value = filter_by["causalKey"]
        assert isinstance(filter_value, str)
        assert filter_value.startswith(f"{trajectory_id}:")
        prev = metadata.get("previousCausalKey")
        if prev is not None:
            assert prev.startswith(f"{trajectory_id}:")
    harness.close()


def test_dependency_order_within_trajectory(tmp_path, screenshot_dir) -> None:
    harness = EngineHarness(
        tmp_path, screenshot_dir, config=make_config(trajectory_concurrency=3)
    )
    engine = harness.open()
    engine.run_until_complete()
    order = harness.client.upload_order
    position = {cid: i for i, cid in enumerate(order)}
    for custom_id, doc in harness.client.documents.items():
        prev = doc["metadata"].get("previousCausalKey")
        if prev is None:
            continue
        predecessor_cid = next(
            cid
            for cid, other in harness.client.documents.items()
            if other["metadata"]["causalKey"] == prev
        )
        assert position[predecessor_cid] < position[custom_id]
    harness.close()


def test_concurrency_1_and_n_produce_identical_documents(
    tmp_path, screenshot_dir
) -> None:
    # Plan section 11.6: identical planned raw documents and hashes.
    client1 = FakeSupermemoryClient()
    harness1 = EngineHarness(
        tmp_path / "c1",
        screenshot_dir,
        client=client1,
        config=make_config(trajectory_concurrency=1),
    )
    harness1.open().run_until_complete()
    harness1.close()

    client4 = FakeSupermemoryClient()
    harness4 = EngineHarness(
        tmp_path / "c4",
        screenshot_dir,
        client=client4,
        config=make_config(trajectory_concurrency=4),
    )
    harness4.open().run_until_complete()
    harness4.close()

    def doc_payloads(client: FakeSupermemoryClient) -> dict:
        return {
            cid: (
                doc["content"],
                doc["metadata"]["causalKey"],
                doc["metadata"].get("previousCausalKey"),
                doc["metadata"]["contentHash"],
            )
            for cid, doc in client.documents.items()
        }

    payload1 = doc_payloads(client1)
    payload4 = doc_payloads(client4)
    # customIds differ only through the concurrency setting in the fingerprint;
    # compare the content/causal structure keyed by causalKey instead.
    by_causal_1 = {v[1]: v for v in payload1.values()}
    by_causal_4 = {v[1]: v for v in payload4.values()}
    assert by_causal_1 == by_causal_4


def test_fingerprint_mismatch_rejected_on_resume(tmp_path, screenshot_dir) -> None:
    harness = EngineHarness(tmp_path, screenshot_dir)
    engine = harness.open()
    engine.run_until_complete()
    harness.close()

    # Same workspace, changed search parameter -> different fingerprint.
    changed = EngineHarness(
        tmp_path,
        screenshot_dir,
        config=make_config(search_limit=7),
    )
    with pytest.raises(FingerprintMismatchError):
        changed.open()
    changed.close()


def test_remote_permanent_failure_surfaces(tmp_path, screenshot_dir) -> None:
    class FailingClient(FakeSupermemoryClient):
        def add_document(self, **kwargs):  # noqa: ANN003
            from supermemory_adapter.errors import PermanentAPIError

            self.add_calls += 1
            raise PermanentAPIError("HTTP 400 bad metadata", status_code=400)

    harness = EngineHarness(
        tmp_path,
        screenshot_dir,
        num_trajectories=1,
        client=FailingClient(),
        config=make_config(trajectory_concurrency=1),
    )
    engine = harness.open()
    with pytest.raises(IngestionFailedError):
        engine.run_until_complete()
    counts = harness.store.status_counts()
    assert counts["documents"].get("failed", 0) >= 1
    harness.close()
