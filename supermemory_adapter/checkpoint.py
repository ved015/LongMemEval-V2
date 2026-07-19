"""SQLite checkpoint store (plan sections 12–14).

One database per official memory workspace/container, WAL mode, transactional
state transitions. Content itself is not stored (plans are deterministic and
re-derived on resume); the store records hashes, remote identifiers, worker
leases, attempts, and an append-only event log. No secrets are ever written.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

from .errors import CheckpointError
from .manifests import utc_now_iso

SCHEMA_VERSION = 1

TRAJECTORY_STATUSES = ("pending", "in_progress", "completed", "failed")
DOCUMENT_STATUSES = ("planned", "uploading", "uploaded", "indexing", "ready", "failed")
QUERY_STATUSES = ("pending", "running", "completed", "failed")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    run_fingerprint TEXT NOT NULL,
    adapter_schema_version INTEGER NOT NULL,
    approach_name TEXT NOT NULL,
    approach_version INTEGER NOT NULL,
    approach_source_hash TEXT NOT NULL,
    upstream_commit TEXT NOT NULL,
    repo_commit TEXT NOT NULL,
    dataset_revision TEXT NOT NULL,
    tier TEXT NOT NULL,
    domain TEXT NOT NULL,
    haystack_hash TEXT NOT NULL,
    container_tag TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trajectories (
    trajectory_id TEXT PRIMARY KEY,
    trajectory_order INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    plan_hash TEXT NOT NULL,
    document_count INTEGER NOT NULL,
    part_count INTEGER NOT NULL,
    status TEXT NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    lease_expires_at REAL,
    last_error TEXT,
    started_at TEXT,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS documents (
    document_key TEXT PRIMARY KEY,
    trajectory_id TEXT NOT NULL REFERENCES trajectories(trajectory_id),
    logical_document_id TEXT NOT NULL,
    document_type TEXT NOT NULL,
    state_index INTEGER,
    step INTEGER,
    document_ordinal INTEGER NOT NULL,
    part_index INTEGER NOT NULL,
    part_count INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    causal_key TEXT NOT NULL,
    previous_causal_keys_json TEXT NOT NULL,
    depends_on_json TEXT NOT NULL,
    allow_parallel_upload INTEGER NOT NULL DEFAULT 0,
    screenshot_path TEXT,
    status TEXT NOT NULL,
    remote_document_id TEXT,
    memory_entry_count INTEGER,
    worker_id TEXT,
    lease_expires_at REAL,
    upload_attempts INTEGER NOT NULL DEFAULT 0,
    poll_attempts INTEGER NOT NULL DEFAULT 0,
    last_http_status INTEGER,
    last_error TEXT,
    created_at TEXT NOT NULL,
    uploaded_at TEXT,
    ready_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_documents_trajectory
    ON documents(trajectory_id, document_ordinal, part_index);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

CREATE TABLE IF NOT EXISTS queries (
    question_id TEXT PRIMARY KEY,
    query_fingerprint TEXT NOT NULL,
    query_text_hash TEXT NOT NULL,
    question_image_hash TEXT,
    status TEXT NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL,
    raw_response_path TEXT,
    normalized_context_path TEXT,
    result_count INTEGER,
    text_item_count INTEGER,
    image_item_count INTEGER,
    last_error TEXT,
    started_at TEXT,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    entity_type TEXT,
    entity_id TEXT,
    details_json TEXT
);
"""


class CheckpointStore:
    """Thread-safe SQLite checkpoint store with per-thread connections."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._closed = False
        self._all_connections: list[sqlite3.Connection] = []
        self._connections_lock = threading.Lock()
        self.worker_process_id = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        # executescript implicitly commits, so DDL runs outside the explicit
        # transaction; it is idempotent (IF NOT EXISTS everywhere).
        self._connection().executescript(_SCHEMA)
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT MAX(version) AS v FROM schema_migrations"
            ).fetchone()
            current = row["v"] if row and row["v"] is not None else 0
            if current == 0:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, utc_now_iso()),
                )
            elif current != SCHEMA_VERSION:
                raise CheckpointError(
                    f"Checkpoint schema version {current} != supported {SCHEMA_VERSION}; "
                    "refusing to open"
                )

    # ------------------------------------------------------------------
    # Connection plumbing

    def _connection(self) -> sqlite3.Connection:
        if self._closed:
            raise CheckpointError("CheckpointStore is closed")
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=60.0,
                isolation_level=None,  # manual transaction control
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=60000")
            self._local.conn = conn
            with self._connections_lock:
                self._all_connections.append(conn)
        return conn

    class _Transaction:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self.conn = conn

        def __enter__(self) -> sqlite3.Connection:
            self.conn.execute("BEGIN IMMEDIATE")
            return self.conn

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            if exc_type is None:
                self.conn.execute("COMMIT")
            else:
                self.conn.execute("ROLLBACK")

    def _transaction(self) -> "CheckpointStore._Transaction":
        return CheckpointStore._Transaction(self._connection())

    def close(self) -> None:
        self._closed = True
        with self._connections_lock:
            for conn in self._all_connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._all_connections.clear()

    # ------------------------------------------------------------------
    # Runs

    def create_run(self, run_row: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, run_fingerprint, adapter_schema_version,
                    approach_name, approach_version, approach_source_hash,
                    upstream_commit, repo_commit, dataset_revision,
                    tier, domain, haystack_hash, container_tag,
                    config_json, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_row["run_id"],
                    run_row["run_fingerprint"],
                    run_row["adapter_schema_version"],
                    run_row["approach_name"],
                    run_row["approach_version"],
                    run_row["approach_source_hash"],
                    run_row["upstream_commit"],
                    run_row["repo_commit"],
                    run_row["dataset_revision"],
                    run_row["tier"],
                    run_row["domain"],
                    run_row["haystack_hash"],
                    run_row["container_tag"],
                    json.dumps(run_row["config"], sort_keys=True),
                    run_row.get("status", "created"),
                    now,
                    now,
                ),
            )

    def get_single_run(self) -> dict[str, Any] | None:
        rows = self._connection().execute("SELECT * FROM runs").fetchall()
        if not rows:
            return None
        if len(rows) > 1:
            raise CheckpointError(
                f"Checkpoint DB {self.db_path} contains {len(rows)} runs; expected 1"
            )
        return dict(rows[0])

    def update_run_status(self, run_id: str, status: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
                (status, utc_now_iso(), run_id),
            )

    # ------------------------------------------------------------------
    # Trajectories

    def upsert_trajectory(
        self,
        *,
        trajectory_id: str,
        trajectory_order: int,
        content_hash: str,
        plan_hash: str,
        document_count: int,
        part_count: int,
    ) -> dict[str, Any]:
        """Create the trajectory row if absent; verify identity if present."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM trajectories WHERE trajectory_id = ?",
                (trajectory_id,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO trajectories (
                        trajectory_id, trajectory_order, content_hash, plan_hash,
                        document_count, part_count, status
                    ) VALUES (?, ?, ?, ?, ?, ?, 'pending')
                    """,
                    (
                        trajectory_id,
                        trajectory_order,
                        content_hash,
                        plan_hash,
                        document_count,
                        part_count,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM trajectories WHERE trajectory_id = ?",
                    (trajectory_id,),
                ).fetchone()
            else:
                if row["content_hash"] != content_hash:
                    raise CheckpointError(
                        f"Trajectory {trajectory_id} content hash changed since "
                        "checkpoint creation; refusing to mix data "
                        f"(stored {row['content_hash'][:12]}, new {content_hash[:12]})"
                    )
                if row["plan_hash"] != plan_hash:
                    raise CheckpointError(
                        f"Trajectory {trajectory_id} document plan changed since "
                        "checkpoint creation; refusing to mix data"
                    )
                if row["trajectory_order"] != trajectory_order:
                    raise CheckpointError(
                        f"Trajectory {trajectory_id} order changed "
                        f"({row['trajectory_order']} -> {trajectory_order})"
                    )
            return dict(row)

    def list_trajectories(self, status: str | None = None) -> list[dict[str, Any]]:
        conn = self._connection()
        if status is None:
            rows = conn.execute(
                "SELECT * FROM trajectories ORDER BY trajectory_order"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM trajectories WHERE status = ? ORDER BY trajectory_order",
                (status,),
            ).fetchall()
        return [dict(row) for row in rows]

    def incomplete_trajectory_ids(self) -> list[str]:
        rows = self._connection().execute(
            "SELECT trajectory_id FROM trajectories WHERE status != 'completed' "
            "ORDER BY trajectory_order"
        ).fetchall()
        return [row["trajectory_id"] for row in rows]

    def claim_trajectory(
        self,
        trajectory_id: str,
        *,
        worker_id: str,
        lease_seconds: float = 900.0,
    ) -> bool:
        """Claim a trajectory for one worker; reclaims expired leases."""
        now = time.time()
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE trajectories
                SET status = 'in_progress',
                    worker_id = ?,
                    lease_expires_at = ?,
                    attempt_count = attempt_count + 1,
                    started_at = COALESCE(started_at, ?)
                WHERE trajectory_id = ?
                  AND status IN ('pending', 'in_progress', 'failed')
                  AND (worker_id IS NULL OR worker_id = ? OR lease_expires_at IS NULL
                       OR lease_expires_at < ?)
                """,
                (worker_id, now + lease_seconds, utc_now_iso(), trajectory_id, worker_id, now),
            )
            return cursor.rowcount == 1

    def renew_trajectory_lease(
        self, trajectory_id: str, *, worker_id: str, lease_seconds: float = 900.0
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE trajectories SET lease_expires_at = ? "
                "WHERE trajectory_id = ? AND worker_id = ?",
                (time.time() + lease_seconds, trajectory_id, worker_id),
            )

    def finish_trajectory(
        self,
        trajectory_id: str,
        *,
        status: str,
        error: str | None = None,
    ) -> None:
        if status not in ("completed", "failed", "pending"):
            raise CheckpointError(f"Invalid trajectory finish status: {status}")
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE trajectories
                SET status = ?, last_error = ?, worker_id = NULL,
                    lease_expires_at = NULL,
                    completed_at = CASE WHEN ? = 'completed' THEN ? ELSE completed_at END
                WHERE trajectory_id = ?
                """,
                (status, error, status, utc_now_iso(), trajectory_id),
            )

    # ------------------------------------------------------------------
    # Documents

    def upsert_planned_documents(self, rows: Iterable[dict[str, Any]]) -> None:
        """Insert planned part rows; verify identity of existing rows."""
        with self._transaction() as conn:
            for row in rows:
                existing = conn.execute(
                    "SELECT document_key, content_hash, causal_key FROM documents "
                    "WHERE document_key = ?",
                    (row["document_key"],),
                ).fetchone()
                if existing is not None:
                    if existing["content_hash"] != row["content_hash"]:
                        raise CheckpointError(
                            f"Document {row['document_key']} content hash changed "
                            "since checkpoint creation; refusing to mix data"
                        )
                    if existing["causal_key"] != row["causal_key"]:
                        raise CheckpointError(
                            f"Document {row['document_key']} causal key changed "
                            "since checkpoint creation"
                        )
                    continue
                conn.execute(
                    """
                    INSERT INTO documents (
                        document_key, trajectory_id, logical_document_id,
                        document_type, state_index, step, document_ordinal,
                        part_index, part_count, content_hash, causal_key,
                        previous_causal_keys_json, depends_on_json,
                        allow_parallel_upload, screenshot_path, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'planned', ?)
                    """,
                    (
                        row["document_key"],
                        row["trajectory_id"],
                        row["logical_document_id"],
                        row["document_type"],
                        row.get("state_index"),
                        row.get("step"),
                        row["document_ordinal"],
                        row["part_index"],
                        row["part_count"],
                        row["content_hash"],
                        row["causal_key"],
                        json.dumps(row.get("previous_causal_keys", [])),
                        json.dumps(row.get("depends_on", [])),
                        1 if row.get("allow_parallel_upload") else 0,
                        row.get("screenshot_path"),
                        utc_now_iso(),
                    ),
                )

    def documents_for_trajectory(self, trajectory_id: str) -> list[dict[str, Any]]:
        rows = self._connection().execute(
            "SELECT * FROM documents WHERE trajectory_id = ? "
            "ORDER BY document_ordinal, part_index",
            (trajectory_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_document_row(self, document_key: str) -> dict[str, Any] | None:
        row = self._connection().execute(
            "SELECT * FROM documents WHERE document_key = ?",
            (document_key,),
        ).fetchone()
        return dict(row) if row else None

    def documents_with_status(self, statuses: tuple[str, ...]) -> list[dict[str, Any]]:
        placeholders = ",".join("?" for _ in statuses)
        rows = self._connection().execute(
            f"SELECT * FROM documents WHERE status IN ({placeholders}) "
            "ORDER BY trajectory_id, document_ordinal, part_index",
            statuses,
        ).fetchall()
        return [dict(row) for row in rows]

    def mark_document_uploading(self, document_key: str, *, worker_id: str) -> int:
        """Transactionally mark uploading and increment the attempt count."""
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET status = 'uploading', worker_id = ?,
                    upload_attempts = upload_attempts + 1
                WHERE document_key = ? AND status IN ('planned', 'uploading', 'failed')
                """,
                (worker_id, document_key),
            )
            if cursor.rowcount != 1:
                row = conn.execute(
                    "SELECT status FROM documents WHERE document_key = ?",
                    (document_key,),
                ).fetchone()
                raise CheckpointError(
                    f"Cannot mark {document_key} uploading from status "
                    f"{row['status'] if row else '<missing>'}"
                )
            row = conn.execute(
                "SELECT upload_attempts FROM documents WHERE document_key = ?",
                (document_key,),
            ).fetchone()
            return int(row["upload_attempts"])

    def set_document_uploaded(
        self, document_key: str, *, remote_document_id: str, http_status: int | None
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'uploaded', remote_document_id = ?,
                    last_http_status = ?, uploaded_at = ?
                WHERE document_key = ?
                """,
                (remote_document_id, http_status, utc_now_iso(), document_key),
            )

    def set_document_indexing(self, document_key: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE documents SET status = 'indexing', "
                "poll_attempts = poll_attempts + 1 WHERE document_key = ?",
                (document_key,),
            )

    def set_document_ready(
        self,
        document_key: str,
        *,
        remote_document_id: str | None = None,
        memory_entry_count: int | None = None,
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'ready',
                    remote_document_id = COALESCE(?, remote_document_id),
                    memory_entry_count = COALESCE(?, memory_entry_count),
                    worker_id = NULL, lease_expires_at = NULL,
                    last_error = NULL, ready_at = COALESCE(ready_at, ?)
                WHERE document_key = ?
                """,
                (remote_document_id, memory_entry_count, utc_now_iso(), document_key),
            )

    def set_document_memory_count(
        self, document_key: str, memory_entry_count: int
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE documents SET memory_entry_count = ? WHERE document_key = ?",
                (memory_entry_count, document_key),
            )

    def set_document_failed(
        self,
        document_key: str,
        *,
        error: str,
        http_status: int | None = None,
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'failed', last_error = ?, last_http_status = ?,
                    worker_id = NULL, lease_expires_at = NULL
                WHERE document_key = ?
                """,
                (error[:2000], http_status, document_key),
            )

    def reset_document_to_planned(self, document_key: str) -> None:
        """Used when reconciliation proves an upload never happened."""
        with self._transaction() as conn:
            conn.execute(
                "UPDATE documents SET status = 'planned', worker_id = NULL, "
                "lease_expires_at = NULL WHERE document_key = ? "
                "AND status IN ('uploading', 'uploaded', 'indexing', 'failed')",
                (document_key,),
            )

    # ------------------------------------------------------------------
    # Queries

    def get_query(self, question_id: str) -> dict[str, Any] | None:
        row = self._connection().execute(
            "SELECT * FROM queries WHERE question_id = ?",
            (question_id,),
        ).fetchone()
        return dict(row) if row else None

    def start_query(
        self,
        *,
        question_id: str,
        query_fingerprint: str,
        query_text_hash: str,
        question_image_hash: str | None,
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO queries (
                    question_id, query_fingerprint, query_text_hash,
                    question_image_hash, status, attempt_count, started_at
                ) VALUES (?, ?, ?, ?, 'running', 1, ?)
                ON CONFLICT(question_id) DO UPDATE SET
                    query_fingerprint = excluded.query_fingerprint,
                    query_text_hash = excluded.query_text_hash,
                    question_image_hash = excluded.question_image_hash,
                    status = 'running',
                    attempt_count = queries.attempt_count + 1,
                    started_at = excluded.started_at,
                    last_error = NULL
                """,
                (
                    question_id,
                    query_fingerprint,
                    query_text_hash,
                    question_image_hash,
                    utc_now_iso(),
                ),
            )

    def complete_query(
        self,
        *,
        question_id: str,
        duration_ms: float,
        raw_response_path: str,
        normalized_context_path: str,
        result_count: int,
        text_item_count: int,
        image_item_count: int,
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE queries
                SET status = 'completed', duration_ms = ?, raw_response_path = ?,
                    normalized_context_path = ?, result_count = ?,
                    text_item_count = ?, image_item_count = ?, completed_at = ?
                WHERE question_id = ?
                """,
                (
                    duration_ms,
                    raw_response_path,
                    normalized_context_path,
                    result_count,
                    text_item_count,
                    image_item_count,
                    utc_now_iso(),
                    question_id,
                ),
            )

    def fail_query(self, *, question_id: str, error: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE queries SET status = 'failed', last_error = ? "
                "WHERE question_id = ?",
                (error[:2000], question_id),
            )

    # ------------------------------------------------------------------
    # Events / summaries

    def record_event(
        self,
        event_type: str,
        *,
        entity_type: str | None = None,
        entity_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO events (timestamp, event_type, entity_type, entity_id, "
                "details_json) VALUES (?, ?, ?, ?, ?)",
                (
                    utc_now_iso(),
                    event_type,
                    entity_type,
                    entity_id,
                    json.dumps(details, sort_keys=True) if details else None,
                ),
            )

    def status_counts(self) -> dict[str, dict[str, int]]:
        conn = self._connection()
        out: dict[str, dict[str, int]] = {}
        for table in ("trajectories", "documents", "queries"):
            rows = conn.execute(
                f"SELECT status, COUNT(*) AS n FROM {table} GROUP BY status"
            ).fetchall()
            out[table] = {row["status"]: row["n"] for row in rows}
        return out

    def counters(self) -> dict[str, Any]:
        conn = self._connection()
        upload_attempts = conn.execute(
            "SELECT COALESCE(SUM(upload_attempts), 0) AS n FROM documents"
        ).fetchone()["n"]
        poll_attempts = conn.execute(
            "SELECT COALESCE(SUM(poll_attempts), 0) AS n FROM documents"
        ).fetchone()["n"]
        zero_memory = conn.execute(
            "SELECT COUNT(*) AS n FROM documents WHERE status = 'ready' "
            "AND memory_entry_count = 0"
        ).fetchone()["n"]
        return {
            "status_counts": self.status_counts(),
            "total_upload_attempts": upload_attempts,
            "total_poll_attempts": poll_attempts,
            "zero_memory_ready_documents": zero_memory,
        }
