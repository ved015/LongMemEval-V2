"""Supermemory memory backend for the official LongMemEval-V2 harness.

Implements the official ``Memory`` contract (insert/query/save/load) on top of
``supermemory_adapter``: pluggable trajectory-to-document conversion,
checkpointed idempotent ingestion into an isolated container, V4 hybrid
search, and official text/image memory-context conversion.

``insert`` enqueues trajectories locally (planning is deterministic and
offline); all remote work happens at a single ingestion barrier before the
first query or save, because the container identity depends on the exact
ordered haystack (plan sections 6.1, 8.2, 11.2). The barrier blocks until
every planned document is remotely ready.
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

from supermemory_adapter import ADAPTER_SCHEMA_VERSION
from supermemory_adapter.approaches import (
    ApproachContext,
    approach_source_hash,
    get_approach,
)
from supermemory_adapter.checkpoint import CheckpointStore
from supermemory_adapter.client import SupermemoryClient
from supermemory_adapter.concurrency import RequestLimiter
from supermemory_adapter.config import (
    SupermemoryAdapterConfig,
    compute_run_identity,
    current_repo_commit,
)
from supermemory_adapter.document_plan import validate_document_plan
from supermemory_adapter.errors import (
    ConfigurationError,
    FingerprintMismatchError,
    SupermemoryAdapterError,
)
from supermemory_adapter.ingestion import IngestionEngine, RunContext
from supermemory_adapter.manifests import (
    assert_no_secret_values,
    atomic_write_json,
    read_json,
    utc_now_iso,
)
from supermemory_adapter.retrieval import SearchRunner, make_screenshot_resolver
from supermemory_adapter.splitter import build_physical_plan

from .memory import Memory, MemoryConfig, MemoryContextItem, register_memory, require
from .trajectory_store import prepare_trajectory_insert

# Keys injected at runtime by the harness / loader; excluded from the adapter
# config and from config reconciliation (they are machine-local paths).
RUNTIME_PARAM_KEYS = frozenset(
    {"workspace_dir", "trajectories_root_dir", "query_trace_dir"}
)
# Run-context keys required in memory_params but validated separately.
CONTEXT_PARAM_KEYS = frozenset({"tier", "domain"})

STATE_DIR_NAME = "supermemory_state"
STATE_FILE_NAME = "adapter_state.json"
CHECKPOINT_DB_NAME = "checkpoint.sqlite3"
QUERY_ARTIFACTS_DIR_NAME = "queries"

# Process-wide request limiter (plan section 11.5): every container and every
# per-question memory instance in this process shares one in-flight HTTP cap.
# The first instance's configured cap wins for the process lifetime.
_GLOBAL_LIMITER: RequestLimiter | None = None
_GLOBAL_LIMITER_LOCK = threading.Lock()


def _shared_request_limiter(max_in_flight: int) -> RequestLimiter:
    global _GLOBAL_LIMITER
    with _GLOBAL_LIMITER_LOCK:
        if _GLOBAL_LIMITER is None:
            _GLOBAL_LIMITER = RequestLimiter(max_in_flight)
        return _GLOBAL_LIMITER


@register_memory
class SupermemoryMemory(Memory):
    memory_type = "supermemory"

    def __init__(self, memory_params: dict[str, object]) -> None:
        super().__init__(memory_params)
        params = dict(memory_params)
        runtime: dict[str, Any] = {
            key: params.pop(key) for key in list(params) if key in RUNTIME_PARAM_KEYS
        }
        tier = params.pop("tier", None)
        domain = params.pop("domain", None)
        require(
            isinstance(tier, str) and tier in {"small", "medium"},
            "supermemory memory_params must include tier ('small' or 'medium')",
        )
        require(
            isinstance(domain, str) and domain in {"web", "enterprise"},
            "supermemory memory_params must include domain ('web' or 'enterprise')",
        )
        self.tier = tier
        self.domain = domain
        self.adapter_config = SupermemoryAdapterConfig.from_memory_params(params)

        workspace_dir = runtime.get("workspace_dir")
        self.workspace_dir = (
            Path(str(workspace_dir)).resolve() if workspace_dir else None
        )
        trajectories_root_dir = runtime.get("trajectories_root_dir")
        self.trajectories_root_dir = (
            Path(str(trajectories_root_dir)).resolve()
            if trajectories_root_dir
            else None
        )

        self._lock = threading.Lock()
        self._pending: list[dict[str, Any]] = []  # ordered insert records
        self._pending_ids: dict[str, str] = {}  # trajectory_id -> fingerprint
        self._ingested = False
        self._loaded_from_save = False
        self._identity = None
        self._store: CheckpointStore | None = None
        self._client: SupermemoryClient | None = None
        self._engine: IngestionEngine | None = None
        self._search_runner: SearchRunner | None = None
        self._runtime_search_limit: int | None = None
        self._harness_cancel_event: threading.Event | None = None
        self._diagnostics_local = threading.local()

    # ------------------------------------------------------------------
    # Config plumbing

    @property
    def memory_config(self) -> MemoryConfig:
        memory_params: dict[str, Any] = {
            "tier": self.tier,
            "domain": self.domain,
            **self.adapter_config.to_memory_params(),
        }
        if self.workspace_dir is not None:
            memory_params["workspace_dir"] = str(self.workspace_dir)
        if self.trajectories_root_dir is not None:
            memory_params["trajectories_root_dir"] = str(self.trajectories_root_dir)
        config: MemoryConfig = {
            "memory_type": self.memory_type,
            "memory_params": memory_params,
        }
        assert_no_secret_values(config, context="supermemory memory_config")
        return config

    @classmethod
    def _comparable_params(cls, memory_config: MemoryConfig) -> dict[str, Any]:
        """Normalize params for reconciliation: strip machine-local paths and
        materialize config defaults so a partial requested config compares
        equal to a fully-serialized saved config."""
        params = dict(memory_config["memory_params"])
        for key in RUNTIME_PARAM_KEYS:
            params.pop(key, None)
        tier = params.pop("tier", None)
        domain = params.pop("domain", None)
        config = SupermemoryAdapterConfig.from_memory_params(params)
        return {"tier": tier, "domain": domain, **config.to_memory_params()}

    @classmethod
    def reconcile_loaded_memory_config(
        cls,
        saved_config: MemoryConfig,
        requested_config: MemoryConfig | None,
    ) -> MemoryConfig:
        require(
            saved_config["memory_type"] == cls.memory_type,
            "Saved memory config type does not match supermemory",
        )
        if requested_config is None:
            return {
                "memory_type": cls.memory_type,
                "memory_params": dict(saved_config["memory_params"]),
            }
        require(
            requested_config["memory_type"] == cls.memory_type,
            "Requested memory config type does not match supermemory",
        )
        saved_params = cls._comparable_params(saved_config)
        requested_params = cls._comparable_params(requested_config)
        if saved_params != requested_params:
            differing = sorted(
                key
                for key in set(saved_params) | set(requested_params)
                if saved_params.get(key) != requested_params.get(key)
            )
            raise FingerprintMismatchError(
                "supermemory requires the requested memory config to exactly "
                "match the saved artifact config (ignoring machine-local "
                f"paths). Differing keys: {differing}"
            )
        return {
            "memory_type": cls.memory_type,
            "memory_params": dict(saved_config["memory_params"]),
        }

    def configure_runtime(self, **kwargs: object) -> None:
        cancel_event = kwargs.get("cancel_event")
        if isinstance(cancel_event, threading.Event):
            self._harness_cancel_event = cancel_event
        search_limit = kwargs.get("search_limit")
        if search_limit is not None:
            require(
                isinstance(search_limit, int)
                and not isinstance(search_limit, bool)
                and search_limit >= 1,
                "supermemory runtime search_limit must be a positive integer",
            )
            self._runtime_search_limit = search_limit
            if self._search_runner is not None:
                self._search_runner.config = replace(
                    self.adapter_config,
                    search_limit=search_limit,
                )
        return None

    # ------------------------------------------------------------------
    # insert

    def insert(self, trajectory: dict[str, object]) -> None:
        require(
            self.trajectories_root_dir is not None,
            "supermemory insert requires trajectories_root_dir (injected by the "
            "harness; set it in memory_params for direct use)",
        )
        require(
            self.workspace_dir is not None,
            "supermemory insert requires workspace_dir (injected by the harness)",
        )
        prepared = prepare_trajectory_insert(
            trajectory, trajectories_root_dir=self.trajectories_root_dir
        )
        with self._lock:
            require(
                not self._ingested,
                "supermemory insert called after the ingestion barrier; "
                "trajectory stream must be complete before the first query",
            )
            existing = self._pending_ids.get(prepared.trajectory_id)
            if existing is not None:
                require(
                    existing == prepared.fingerprint,
                    f"Trajectory {prepared.trajectory_id} was inserted twice with "
                    "different content",
                )
                return  # idempotent duplicate insert
            self._pending_ids[prepared.trajectory_id] = prepared.fingerprint
            self._pending.append(
                {
                    "trajectory_id": prepared.trajectory_id,
                    "raw": trajectory,
                    "prepared": prepared,
                }
            )

    # ------------------------------------------------------------------
    # Ingestion barrier

    def _state_dir(self) -> Path:
        require(self.workspace_dir is not None, "workspace_dir is required")
        return self.workspace_dir / STATE_DIR_NAME

    def _ensure_ingested(self) -> None:
        with self._lock:
            if self._ingested:
                return
            require(
                bool(self._pending),
                "supermemory query/save requires at least one inserted trajectory",
            )
            self._run_ingestion_locked()
            self._ingested = True

    def _build_run_identity(self, ordered_ids: list[str]):
        approach = get_approach(self.adapter_config.approach)
        if (
            self.adapter_config.approach_version is not None
            and approach.version != self.adapter_config.approach_version
        ):
            raise ConfigurationError(
                f"Approach {approach.name!r} has version {approach.version}, but "
                f"the config pins approach_version={self.adapter_config.approach_version}"
            )
        source_hash = approach_source_hash(approach.name)
        identity = compute_run_identity(
            self.adapter_config,
            tier=self.tier,
            domain=self.domain,
            ordered_trajectory_ids=ordered_ids,
            approach_name=approach.name,
            approach_version=approach.version,
            approach_source_hash=source_hash,
        )
        return approach, source_hash, identity

    def _open_client(self) -> SupermemoryClient:
        limiter = _shared_request_limiter(self.adapter_config.max_in_flight_requests)
        return SupermemoryClient(
            base_url=self.adapter_config.resolve_base_url(),
            api_key=self.adapter_config.resolve_api_key(),
            limiter=limiter,
            request_timeout_seconds=self.adapter_config.request_timeout_seconds,
            connect_timeout_seconds=self.adapter_config.connect_timeout_seconds,
            max_attempts=self.adapter_config.max_upload_attempts,
            backoff_base_seconds=self.adapter_config.backoff_base_seconds,
            backoff_max_seconds=self.adapter_config.backoff_max_seconds,
            event_logger=self._limiter_event,
        )

    def _limiter_event(self, event: str, details: dict) -> None:
        store = self._store
        if store is not None:
            try:
                store.record_event(event, details=details)
            except Exception:
                pass

    def close(self) -> None:
        """Close HTTP and per-thread SQLite resources deterministically."""
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None
            if self._store is not None:
                self._store.close()
                self._store = None

    def _run_ingestion_locked(self) -> None:
        state_dir = self._state_dir()
        state_dir.mkdir(parents=True, exist_ok=True)
        ordered_ids = [record["trajectory_id"] for record in self._pending]
        approach, source_hash, identity = self._build_run_identity(ordered_ids)
        self._identity = identity
        run_id = f"run-{identity.run_fingerprint[:16]}"

        self._store = CheckpointStore(state_dir / CHECKPOINT_DB_NAME)
        self._client = self._open_client()
        run_context = RunContext(
            identity=identity,
            run_id=run_id,
            tier=self.tier,
            domain=self.domain,
            approach_name=approach.name,
            approach_version=approach.version,
            approach_source_hash=source_hash,
        )
        self._engine = IngestionEngine(
            store=self._store,
            client=self._client,
            config=self.adapter_config,
            run_context=run_context,
        )
        self._engine.ensure_run(config_payload=identity.payload)
        self._write_run_manifest(state_dir, run_id, identity, approach, source_hash)

        for order, record in enumerate(self._pending):
            prepared = record["prepared"]
            simplified = prepared.simplified
            context = ApproachContext(
                trajectory_id=record["trajectory_id"],
                trajectory_order=order,
                tier=self.tier,
                domain=self.domain,
                simplified_trajectory=ApproachContext.freeze(dict(simplified)),
                screenshot_paths=tuple(
                    str(path) for path in prepared.screenshot_sources
                ),
                data_root=(
                    str(self.trajectories_root_dir)
                    if self.trajectories_root_dir
                    else None
                ),
            )
            plan = approach.plan(record["raw"], context)
            validated = validate_document_plan(
                plan,
                approach=approach,
                trajectory=record["raw"],
                context=context,
                config=self.adapter_config,
            )
            physical = build_physical_plan(
                validated, max_document_chars=self.adapter_config.max_document_chars
            )
            self._engine.register_trajectory(
                physical_plan=physical,
                trajectory_order=order,
                content_hash=prepared.fingerprint,
            )

        summary = self._engine.run_until_complete(progress=self._print_progress)
        atomic_write_json(state_dir / "ingestion_summary.json", summary)
        self._init_search_runner(state_dir, identity)

    def _init_search_runner(self, state_dir: Path, identity: Any) -> None:
        roots: list[Path] = []
        if self.trajectories_root_dir is not None:
            roots.append(self.trajectories_root_dir)
            roots.append(self.trajectories_root_dir / "screenshots")
        require(self._client is not None, "client must be open")
        require(self._store is not None, "store must be open")
        search_config = self.adapter_config
        if self._runtime_search_limit is not None:
            search_config = replace(
                search_config,
                search_limit=self._runtime_search_limit,
            )
        self._search_runner = SearchRunner(
            client=self._client,
            store=self._store,
            config=search_config,
            identity=identity,
            artifacts_dir=state_dir / QUERY_ARTIFACTS_DIR_NAME,
            screenshot_resolver=make_screenshot_resolver(roots),
        )

    def _write_run_manifest(
        self, state_dir: Path, run_id: str, identity: Any, approach: Any, source_hash: str
    ) -> None:
        manifest = {
            "run_id": run_id,
            "run_fingerprint": identity.run_fingerprint,
            "config_hash": identity.config_hash,
            "haystack_hash": identity.haystack_hash,
            "container_tag": identity.container_tag,
            "tier": self.tier,
            "domain": self.domain,
            "adapter_schema_version": ADAPTER_SCHEMA_VERSION,
            "approach": {
                "name": approach.name,
                "version": approach.version,
                "source_hash": source_hash,
                "declared_invariants": list(approach.declared_invariants()),
            },
            "repo_commit": current_repo_commit(),
            "fingerprint_payload": identity.payload,
            "query_image_used_for_search": False,
            "written_at_utc": utc_now_iso(),
        }
        assert_no_secret_values(manifest, context="run manifest")
        atomic_write_json(state_dir / "run_manifest.json", manifest)

    def _print_progress(self, snapshot: dict[str, Any]) -> None:
        if (
            self._harness_cancel_event is not None
            and self._harness_cancel_event.is_set()
            and self._engine is not None
        ):
            self._engine.stop_flag.set()
        counts = snapshot.get("status_counts", {})
        traj = counts.get("trajectories", {})
        docs = counts.get("documents", {})
        print(
            f"[supermemory][{snapshot.get('container_tag')}] "
            f"trajectories done={traj.get('completed', 0)} "
            f"in_progress={traj.get('in_progress', 0)} "
            f"pending={traj.get('pending', 0)} failed={traj.get('failed', 0)} | "
            f"documents ready={docs.get('ready', 0)} "
            f"indexing={docs.get('indexing', 0)} planned={docs.get('planned', 0)} "
            f"failed={docs.get('failed', 0)}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # query

    def query(
        self,
        query: str,
        query_image: str | None = None,
    ) -> list[MemoryContextItem]:
        require(isinstance(query, str) and query.strip() != "", "query must be non-empty")
        self._ensure_ingested()
        require(self._search_runner is not None, "search runner not initialized")
        query_context = self.get_query_context()
        question_id = query_context.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            from supermemory_adapter.manifests import sha256_hex

            question_id = f"adhoc-{sha256_hex(query)[:16]}"
        outcome = self._search_runner.run(
            question_id=question_id,
            query_text=query,
            query_image_path=query_image,
        )
        self._diagnostics_local.last = outcome.diagnostics
        return [
            {"type": item["type"], "value": item["value"]}
            for item in outcome.context_items
        ]

    def post_query_hook(
        self,
        *,
        query: str,
        query_image: str | None,
        memory_context: list[MemoryContextItem],
    ) -> dict[str, object] | None:
        diagnostics = getattr(self._diagnostics_local, "last", None)
        if isinstance(diagnostics, dict):
            return {"supermemory": diagnostics}
        return None

    # ------------------------------------------------------------------
    # save / load

    def _save_backend(self, output_dir: Path) -> None:
        self._ensure_ingested()
        require(self._store is not None, "store must be open")
        require(self._identity is not None, "identity must be computed")
        source_state = self._state_dir()
        target_state = Path(output_dir) / STATE_DIR_NAME
        target_state.mkdir(parents=True, exist_ok=True)

        # Consistent SQLite snapshot via the backup API.
        source_conn = sqlite3.connect(str(source_state / CHECKPOINT_DB_NAME))
        try:
            target_conn = sqlite3.connect(str(target_state / CHECKPOINT_DB_NAME))
            try:
                source_conn.backup(target_conn)
            finally:
                target_conn.close()
        finally:
            source_conn.close()

        for name in ("run_manifest.json", "ingestion_summary.json"):
            source_file = source_state / name
            if source_file.exists():
                shutil.copy2(source_file, target_state / name)
        source_queries = source_state / QUERY_ARTIFACTS_DIR_NAME
        if source_queries.exists():
            target_queries = target_state / QUERY_ARTIFACTS_DIR_NAME
            if target_queries.exists():
                shutil.rmtree(target_queries)
            shutil.copytree(source_queries, target_queries)

        state_payload = {
            "adapter_schema_version": ADAPTER_SCHEMA_VERSION,
            "run_fingerprint": self._identity.run_fingerprint,
            "container_tag": self._identity.container_tag,
            "haystack_hash": self._identity.haystack_hash,
            "ordered_trajectory_ids": [r["trajectory_id"] for r in self._pending],
            "trajectory_fingerprints": dict(self._pending_ids),
            "tier": self.tier,
            "domain": self.domain,
            "saved_at_utc": utc_now_iso(),
        }
        assert_no_secret_values(state_payload, context="adapter_state.json")
        atomic_write_json(target_state / STATE_FILE_NAME, state_payload)

    def _load_backend(self, input_dir: Path) -> None:
        state_dir = Path(input_dir) / STATE_DIR_NAME
        state_payload = read_json(state_dir / STATE_FILE_NAME)
        require(
            state_payload.get("adapter_schema_version") == ADAPTER_SCHEMA_VERSION,
            "Saved supermemory state uses adapter schema "
            f"{state_payload.get('adapter_schema_version')}, expected "
            f"{ADAPTER_SCHEMA_VERSION}",
        )
        require(
            state_payload.get("tier") == self.tier
            and state_payload.get("domain") == self.domain,
            "Saved supermemory state tier/domain does not match the requested config",
        )
        ordered_ids = state_payload.get("ordered_trajectory_ids")
        require(
            isinstance(ordered_ids, list) and ordered_ids,
            "Saved supermemory state is missing ordered_trajectory_ids",
        )
        _, _, identity = self._build_run_identity(list(ordered_ids))
        if identity.run_fingerprint != state_payload.get("run_fingerprint"):
            raise FingerprintMismatchError(
                "Recomputed run fingerprint does not match the saved memory "
                "state. Code, data, or configuration changed since the save.\n"
                f"  saved:      {state_payload.get('run_fingerprint')}\n"
                f"  recomputed: {identity.run_fingerprint}"
            )
        self.workspace_dir = Path(input_dir).resolve()
        self._identity = identity
        self._store = CheckpointStore(state_dir / CHECKPOINT_DB_NAME)
        run_row = self._store.get_single_run()
        require(run_row is not None, "Saved checkpoint DB contains no run row")
        require(
            run_row["run_fingerprint"] == identity.run_fingerprint,
            "Saved checkpoint DB fingerprint does not match adapter_state.json",
        )
        incomplete = self._store.incomplete_trajectory_ids()
        if incomplete:
            raise SupermemoryAdapterError(
                f"Saved memory state has {len(incomplete)} incomplete "
                f"trajectories (first: {incomplete[0]}); it cannot serve queries"
            )
        self._client = self._open_client()
        self._init_search_runner(state_dir, identity)
        fingerprints = state_payload.get("trajectory_fingerprints")
        self._pending = [{"trajectory_id": tid} for tid in ordered_ids]
        self._pending_ids = (
            dict(fingerprints) if isinstance(fingerprints, dict) else {}
        )
        self._ingested = True
        self._loaded_from_save = True
