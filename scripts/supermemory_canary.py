#!/usr/bin/env python3
"""Ingest exactly one real trajectory into an isolated canary container.

This is deliberately separate from the official benchmark haystack. It is for
document/memory inspection, resume validation, and an optional V4 search before
committing to a full 100-trajectory Small ingestion.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.public_data import load_haystack, load_questions, load_trajectories  # noqa: E402
from memory_modules.memory import MEMORY_TYPES  # noqa: E402
from supermemory_adapter.config import (  # noqa: E402
    SupermemoryAdapterConfig,
    load_dotenv_local,
)
from supermemory_adapter.manifests import read_json  # noqa: E402
from supermemory_adapter.preflight_gate import validate_preflight_gate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=os.getenv("DATA_ROOT"))
    parser.add_argument("--tier", choices=["small", "medium"], default="small")
    parser.add_argument("--domain", choices=["web", "enterprise"], required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--trajectory-id")
    selection.add_argument(
        "--question-id",
        help="Select a trajectory from this question's ordered official haystack",
    )
    parser.add_argument(
        "--trajectory-position",
        type=int,
        default=0,
        help="Zero-based position used with --question-id (default: first)",
    )
    parser.add_argument("--approach", default=os.getenv("SUPERMEMORY_APPROACH"))
    parser.add_argument("--config-json", default=os.getenv("SUPERMEMORY_CONFIG_JSON"))
    parser.add_argument(
        "--container-tag",
        default=None,
        help="Exact fresh Supermemory container tag for this one-trajectory run",
    )
    parser.add_argument(
        "--dataset-revision",
        default=os.getenv("SUPERMEMORY_DATASET_REVISION", "unspecified"),
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--query",
        default=None,
        help="Optional V4 hybrid query after ingestion (reader/evaluator are not called)",
    )
    return parser.parse_args()


def resolve_trajectory_id(args: argparse.Namespace, data_root: Path) -> str:
    if args.trajectory_id:
        return str(args.trajectory_id)
    if args.trajectory_position < 0:
        raise SystemExit("--trajectory-position must be >= 0")
    question = next(
        (q for q in load_questions(data_root) if q.get("id") == args.question_id),
        None,
    )
    if question is None:
        raise SystemExit(f"Unknown question id: {args.question_id}")
    if question.get("domain") != args.domain:
        raise SystemExit(
            f"Question {args.question_id} belongs to {question.get('domain')}, "
            f"not {args.domain}"
        )
    ordered = load_haystack(data_root, args.tier).get(str(args.question_id), [])
    if args.trajectory_position >= len(ordered):
        raise SystemExit(
            f"Question {args.question_id} has {len(ordered)} trajectories; "
            f"position {args.trajectory_position} is out of range"
        )
    return ordered[args.trajectory_position]


def main() -> None:
    load_dotenv_local(REPO_ROOT)
    args = parse_args()
    if not args.data_root:
        raise SystemExit("Missing DATA_ROOT or --data-root")
    if not args.approach:
        raise SystemExit("Missing SUPERMEMORY_APPROACH or --approach")
    if args.dataset_revision == "unspecified":
        raise SystemExit(
            "Set SUPERMEMORY_DATASET_REVISION to the exact dataset snapshot/revision"
        )

    data_root = Path(args.data_root).expanduser().resolve()
    trajectories = load_trajectories(data_root)
    trajectory_id = resolve_trajectory_id(args, data_root)
    raw = trajectories.get(trajectory_id)
    if raw is None:
        raise SystemExit(f"Unknown trajectory id: {trajectory_id}")
    if raw.get("domain") != args.domain:
        raise SystemExit(
            f"Trajectory {trajectory_id} belongs to {raw.get('domain')}, not {args.domain}"
        )

    overrides: dict = {}
    if args.config_json:
        payload = json.loads(
            Path(args.config_json).expanduser().resolve().read_text(encoding="utf-8")
        )
        if not isinstance(payload, dict):
            raise SystemExit("--config-json must contain a JSON object")
        overrides = payload
    config_params = {
        **overrides,
        "approach": args.approach,
        "dataset_revision": args.dataset_revision,
        # Never share a remote namespace with an official benchmark run,
        # even if a future tier happens to contain this exact haystack.
        "container_prefix": "lme-v2-canary",
    }
    if args.container_tag:
        config_params["container_tag_override"] = args.container_tag
    config = SupermemoryAdapterConfig.from_memory_params(config_params)
    validate_preflight_gate(
        repo_root=REPO_ROOT,
        base_url=config.resolve_base_url(),
        required_search_limit=config.search_limit,
        max_age_hours=float(os.getenv("SUPERMEMORY_PREFLIGHT_MAX_AGE_HOURS", "24")),
    )

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else REPO_ROOT
        / "supermemory_runs"
        / f"canary-{args.tier}-{args.domain}-{trajectory_id}"
    )
    workspace_dir = output_dir / "workspace"
    memory_cls = MEMORY_TYPES["supermemory"]
    memory = memory_cls(
        {
            "tier": args.tier,
            "domain": args.domain,
            **config.to_memory_params(),
            "workspace_dir": str(workspace_dir),
            "trajectories_root_dir": str(data_root),
        }
    )
    try:
        memory.insert(raw)
        context_items = None
        if args.query:
            memory.set_query_context(
                question_id=f"canary-{trajectory_id}",
                question_type="canary",
                question_item={},
            )
            try:
                context_items = memory.query(args.query)
            finally:
                memory.clear_query_context()
        memory.save_memory(output_dir / "memory_state")
    finally:
        memory.close()

    manifest_path = workspace_dir / "supermemory_state" / "run_manifest.json"
    manifest = read_json(manifest_path)
    print(
        json.dumps(
            {
                "trajectory_id": trajectory_id,
                "container_tag": manifest.get("container_tag"),
                "run_fingerprint": manifest.get("run_fingerprint"),
                "workspace": str(workspace_dir),
                "saved_memory": str(output_dir / "memory_state"),
                "retrieved_context_items": (
                    len(context_items) if context_items is not None else None
                ),
                "ui_note": "Open the printed container tag in the Supermemory web app",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
