#!/usr/bin/env python3
"""Inspect a supermemory run's checkpoint state (plan section 25).

Answers the operator questions: what is blocking, which documents failed or
produced zero memories, which remote IDs belong to a trajectory, what resume
will do next, and whether a question was served from the query cache.

Usage:
  python scripts/inspect_supermemory_run.py --output-dir runs/supermemory_web_small
  python scripts/inspect_supermemory_run.py --state-dir <...>/supermemory_state \
      [--trajectory <id>] [--events 20] [--failed] [--zero-memory] [--queries]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from supermemory_adapter.checkpoint import CheckpointStore  # noqa: E402

STATE_DIR_NAME = "supermemory_state"


def find_state_dirs(output_dir: Path) -> list[Path]:
    found: list[Path] = []
    for candidate in (
        output_dir / "memory_workspace" / "shared" / STATE_DIR_NAME,
        output_dir / "memory_state" / STATE_DIR_NAME,
    ):
        if candidate.exists():
            found.append(candidate)
    workspace_root = output_dir / "memory_workspace"
    if workspace_root.exists():
        for child in sorted(workspace_root.iterdir()):
            candidate = child / STATE_DIR_NAME
            if child.name != "shared" and candidate.exists():
                found.append(candidate)
    return found


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Harness output dir")
    parser.add_argument("--state-dir", default=None, help="Direct supermemory_state dir")
    parser.add_argument("--trajectory", default=None, help="Show one trajectory's documents")
    parser.add_argument("--events", type=int, default=0, help="Show last N events")
    parser.add_argument("--failed", action="store_true", help="List failed documents")
    parser.add_argument("--zero-memory", action="store_true", help="List ready docs with 0 memories")
    parser.add_argument("--queries", action="store_true", help="List query cache rows")
    parser.add_argument("--json", action="store_true", help="Machine-readable output")
    return parser.parse_args()


def inspect_state_dir(state_dir: Path, args: argparse.Namespace) -> dict:
    store = CheckpointStore(state_dir / "checkpoint.sqlite3")
    try:
        run_row = store.get_single_run()
        counters = store.counters()
        incomplete = store.incomplete_trajectory_ids()
        payload: dict = {
            "state_dir": str(state_dir),
            "run": {
                key: run_row.get(key)
                for key in (
                    "run_id",
                    "run_fingerprint",
                    "container_tag",
                    "tier",
                    "domain",
                    "approach_name",
                    "approach_version",
                    "status",
                    "created_at",
                    "updated_at",
                )
            }
            if run_row
            else None,
            "counters": counters,
            "incomplete_trajectories": incomplete[:20],
            "incomplete_trajectory_count": len(incomplete),
            "resume_will": (
                "reconcile in-flight documents, then continue the first "
                f"{len(incomplete)} incomplete trajectories in official order"
                if incomplete
                else "skip ingestion entirely (all trajectories completed)"
            ),
        }
        conn = store._connection()
        if args.trajectory:
            payload["trajectory_documents"] = [
                {
                    "document_key": row["document_key"],
                    "logical_document_id": row["logical_document_id"],
                    "ordinal": row["document_ordinal"],
                    "part": f"{row['part_index'] + 1}/{row['part_count']}",
                    "status": row["status"],
                    "remote_document_id": row["remote_document_id"],
                    "memory_entry_count": row["memory_entry_count"],
                    "upload_attempts": row["upload_attempts"],
                    "last_error": row["last_error"],
                }
                for row in store.documents_for_trajectory(args.trajectory)
            ]
        if args.failed:
            payload["failed_documents"] = [
                {
                    "document_key": row["document_key"],
                    "trajectory_id": row["trajectory_id"],
                    "last_error": row["last_error"],
                    "last_http_status": row["last_http_status"],
                    "upload_attempts": row["upload_attempts"],
                }
                for row in store.documents_with_status(("failed",))
            ]
        if args.zero_memory:
            rows = conn.execute(
                "SELECT document_key, trajectory_id, logical_document_id FROM documents "
                "WHERE status = 'ready' AND memory_entry_count = 0 "
                "ORDER BY trajectory_id, document_ordinal"
            ).fetchall()
            payload["zero_memory_documents"] = [dict(row) for row in rows]
        if args.queries:
            rows = conn.execute(
                "SELECT question_id, status, duration_ms, result_count, "
                "text_item_count, image_item_count, attempt_count, completed_at "
                "FROM queries ORDER BY question_id"
            ).fetchall()
            payload["queries"] = [dict(row) for row in rows]
        if args.events:
            rows = conn.execute(
                "SELECT timestamp, event_type, entity_type, entity_id, details_json "
                "FROM events ORDER BY event_id DESC LIMIT ?",
                (args.events,),
            ).fetchall()
            payload["recent_events"] = [dict(row) for row in rows]
        blocking = store.documents_with_status(("uploading", "uploaded", "indexing"))
        payload["currently_blocking_documents"] = [
            {
                "document_key": row["document_key"],
                "trajectory_id": row["trajectory_id"],
                "status": row["status"],
                "poll_attempts": row["poll_attempts"],
            }
            for row in blocking[:10]
        ]
        return payload
    finally:
        store.close()


def main() -> None:
    args = parse_args()
    state_dirs: list[Path] = []
    if args.state_dir:
        state_dirs = [Path(args.state_dir)]
    elif args.output_dir:
        state_dirs = find_state_dirs(Path(args.output_dir))
        if not state_dirs:
            raise SystemExit(
                f"No {STATE_DIR_NAME} directories found under {args.output_dir}"
            )
    else:
        raise SystemExit("Pass --output-dir or --state-dir")

    reports = [inspect_state_dir(state_dir, args) for state_dir in state_dirs]
    if args.json:
        print(json.dumps(reports, indent=2, default=str))
        return
    for report in reports:
        print(f"\n=== {report['state_dir']} ===")
        run = report.get("run")
        if run:
            print(
                f"run={run['run_id']} container={run['container_tag']} "
                f"tier={run['tier']} domain={run['domain']} status={run['status']}"
            )
            print(f"approach={run['approach_name']} v{run['approach_version']}")
            print(f"fingerprint={run['run_fingerprint']}")
        counters = report["counters"]
        print(f"status_counts={json.dumps(counters['status_counts'])}")
        print(
            f"upload_attempts={counters['total_upload_attempts']} "
            f"poll_attempts={counters['total_poll_attempts']} "
            f"zero_memory_ready={counters['zero_memory_ready_documents']}"
        )
        print(f"resume: {report['resume_will']}")
        if report["currently_blocking_documents"]:
            print("blocking documents:")
            for doc in report["currently_blocking_documents"]:
                print(
                    f"  {doc['document_key']} ({doc['trajectory_id']}) "
                    f"{doc['status']} polls={doc['poll_attempts']}"
                )
        for key in (
            "trajectory_documents",
            "failed_documents",
            "zero_memory_documents",
            "queries",
            "recent_events",
        ):
            if key in report:
                print(f"{key}:")
                print(json.dumps(report[key], indent=2, default=str))


if __name__ == "__main__":
    main()
