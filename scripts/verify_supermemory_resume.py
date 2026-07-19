#!/usr/bin/env python3
"""Verify that a supermemory run can resume safely (plan section 14).

Checks, without any network call:
  - the checkpoint DB contains exactly one run;
  - the stored fingerprint payload re-hashes to the stored run fingerprint
    (detects tampering / partial writes);
  - the stored adapter schema and code-version pins match the current code;
  - lists what resume would do (incomplete trajectories / ambiguous documents).

Exit code 0 means resume is safe with the same configuration; the real
resume additionally recomputes the fingerprint from the live dataset and
configuration inside the harness (rejecting any drift).

Usage:
  python scripts/verify_supermemory_resume.py --output-dir runs/supermemory_web_small
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from supermemory_adapter import (  # noqa: E402
    ADAPTER_SCHEMA_VERSION,
    DOCUMENT_PLAN_VERSION,
    SPLITTER_VERSION,
)
from supermemory_adapter.checkpoint import CheckpointStore  # noqa: E402
from supermemory_adapter.manifests import stable_hash  # noqa: E402

from inspect_supermemory_run import STATE_DIR_NAME, find_state_dirs  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--state-dir", default=None)
    return parser.parse_args()


def verify_state_dir(state_dir: Path) -> list[str]:
    problems: list[str] = []
    store = CheckpointStore(state_dir / "checkpoint.sqlite3")
    try:
        run_row = store.get_single_run()
        if run_row is None:
            return [f"{state_dir}: checkpoint DB has no run row"]
        try:
            payload = json.loads(run_row["config_json"])
        except json.JSONDecodeError:
            return [f"{state_dir}: run config_json is not valid JSON"]
        recomputed = stable_hash(payload)
        if recomputed != run_row["run_fingerprint"]:
            problems.append(
                f"{state_dir}: stored fingerprint payload does not hash to the "
                f"stored run fingerprint (stored {run_row['run_fingerprint'][:12]}, "
                f"recomputed {recomputed[:12]})"
            )
        if run_row["adapter_schema_version"] != ADAPTER_SCHEMA_VERSION:
            problems.append(
                f"{state_dir}: adapter schema {run_row['adapter_schema_version']} "
                f"!= current {ADAPTER_SCHEMA_VERSION}"
            )
        if payload.get("document_plan_version") != DOCUMENT_PLAN_VERSION:
            problems.append(
                f"{state_dir}: document_plan_version changed "
                f"({payload.get('document_plan_version')} -> {DOCUMENT_PLAN_VERSION})"
            )
        if payload.get("splitter_version") != SPLITTER_VERSION:
            problems.append(
                f"{state_dir}: splitter_version changed "
                f"({payload.get('splitter_version')} -> {SPLITTER_VERSION})"
            )
        incomplete = store.incomplete_trajectory_ids()
        ambiguous = store.documents_with_status(("uploading", "uploaded", "indexing"))
        failed = store.documents_with_status(("failed",))
        print(f"\n=== {state_dir} ===")
        print(f"container={run_row['container_tag']}")
        print(f"fingerprint={run_row['run_fingerprint']}")
        print(f"incomplete_trajectories={len(incomplete)}")
        print(f"ambiguous_documents={len(ambiguous)} (will be reconciled remotely)")
        print(f"failed_documents={len(failed)}")
        if incomplete:
            print(f"resume continues from: {incomplete[:5]}")
        else:
            print("resume will skip ingestion (all trajectories completed)")
        queries = store.status_counts().get("queries", {})
        if queries:
            print(f"query cache: {queries}")
    finally:
        store.close()
    return problems


def main() -> None:
    args = parse_args()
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

    problems: list[str] = []
    for state_dir in state_dirs:
        problems.extend(verify_state_dir(state_dir))
    if problems:
        print("\nRESUME BLOCKED:")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)
    print("\nResume is safe: fingerprints intact, no schema drift.")
    print("Resume command: evaluation/scripts/resume_supermemory.sh")


if __name__ == "__main__":
    main()
