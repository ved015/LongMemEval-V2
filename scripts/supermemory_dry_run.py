#!/usr/bin/env python3
"""Offline dry run and capacity estimation (plan section 23).

Processes the selected tier without any network calls: runs the configured
approach over every trajectory of every selected haystack, validates and
splits the resulting plans, and reports document/part/char counts, split
statistics, screenshot totals, expected containers, concurrency, and the
resolved run fingerprints.

Usage:
  python scripts/supermemory_dry_run.py \
    --data-root "$DATA_ROOT" --tier small --approach <name> [--domain web]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.public_data import load_haystack, load_questions, load_trajectories  # noqa: E402
from memory_modules.trajectory_store import prepare_trajectory_insert  # noqa: E402
from supermemory_adapter.approaches import (  # noqa: E402
    ApproachContext,
    approach_source_hash,
    available_approaches,
    get_approach,
)
from supermemory_adapter.config import (  # noqa: E402
    SupermemoryAdapterConfig,
    compute_run_identity,
    load_dotenv_local,
)
from supermemory_adapter.document_plan import validate_document_plan  # noqa: E402
from supermemory_adapter.errors import SupermemoryAdapterError  # noqa: E402
from supermemory_adapter.manifests import atomic_write_json, utc_now_iso  # noqa: E402
from supermemory_adapter.splitter import build_physical_plan  # noqa: E402

LLM_EVAL_FUNCTIONS = ("llm_abstention_checker", "llm_gotchas_checker")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--tier", choices=["small", "medium"], required=True)
    parser.add_argument("--domain", choices=["web", "enterprise"], default=None,
                        help="Restrict to one domain (default: both)")
    parser.add_argument("--approach", required=True)
    parser.add_argument("--config-json", default=None,
                        help="Optional JSON file of SupermemoryAdapterConfig overrides")
    parser.add_argument("--dataset-revision", default="unspecified")
    parser.add_argument("--output", default=None,
                        help="Report path (default: supermemory_runs/dry_run_<tier>.json)")
    parser.add_argument("--limit-haystacks", type=int, default=None,
                        help="Only analyze the first N unique haystacks (quick check)")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> SupermemoryAdapterConfig:
    params: dict = {
        "approach": args.approach,
        "dataset_revision": args.dataset_revision,
    }
    if args.config_json:
        overrides = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise SystemExit("--config-json must contain a JSON object")
        params.update(overrides)
    return SupermemoryAdapterConfig.from_memory_params(params)


def main() -> None:
    load_dotenv_local(REPO_ROOT)
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    config = build_config(args)

    approaches = available_approaches()
    if args.approach not in approaches:
        raise SystemExit(
            f"Unknown approach {args.approach!r}. Registered: {sorted(approaches) or '(none)'}"
        )
    approach = get_approach(args.approach)
    source_hash = approach_source_hash(args.approach)

    questions = load_questions(data_root)
    haystack_mapping = load_haystack(data_root, args.tier)
    trajectories = load_trajectories(data_root)
    domains = [args.domain] if args.domain else ["web", "enterprise"]

    report: dict = {
        "generated_at_utc": utc_now_iso(),
        "tier": args.tier,
        "domains": domains,
        "dataset_root": str(data_root),
        "dataset_revision": args.dataset_revision,
        "approach": {
            "name": approach.name,
            "version": approach.version,
            "source_hash": source_hash,
            "declared_invariants": list(approach.declared_invariants()),
        },
        "config": config.to_memory_params(),
        "concurrency": {
            **config.concurrency_payload(),
            "expected_max_simultaneous_trajectory_workers": config.trajectory_concurrency,
            "expected_max_simultaneous_requests": config.max_in_flight_requests,
        },
        "per_domain": {},
    }
    errors: list[str] = []

    for domain in domains:
        domain_questions = [q for q in questions if q.get("domain") == domain]
        question_ids = [str(q["id"]) for q in domain_questions]
        selected_haystacks: dict[tuple[str, ...], list[str]] = {}
        for qid in question_ids:
            ids = tuple(haystack_mapping.get(qid, ()))
            if not ids:
                errors.append(f"{domain}: question {qid} has no haystack entry")
                continue
            selected_haystacks.setdefault(ids, []).append(qid)
        haystack_items = list(selected_haystacks.items())
        if args.limit_haystacks is not None:
            haystack_items = haystack_items[: args.limit_haystacks]

        domain_stats = {
            "question_count": len(domain_questions),
            "questions_with_image": sum(
                1 for q in domain_questions if q.get("image")
            ),
            "llm_evaluator_questions": sum(
                1
                for q in domain_questions
                if any(str(q.get("eval_function", "")).startswith(name) for name in LLM_EVAL_FUNCTIONS)
            ),
            "unique_haystacks": len(selected_haystacks),
            "analyzed_haystacks": len(haystack_items),
            "expected_container_count": len(selected_haystacks),
            "haystacks": [],
        }

        for ordered_ids, qids in haystack_items:
            unique_ids = list(ordered_ids)
            stats = {
                "question_ids": qids[:10] + (["..."] if len(qids) > 10 else []),
                "question_count": len(qids),
                "trajectory_count": len(unique_ids),
                "logical_documents": 0,
                "physical_parts": 0,
                "total_content_chars": 0,
                "estimated_tokens_chars_div_4": 0,
                "largest_logical_document_chars": 0,
                "largest_logical_document_id": None,
                "documents_requiring_split": 0,
                "split_details": [],
                "screenshot_count": 0,
                "screenshot_bytes": 0,
            }
            identity = None
            try:
                for order, trajectory_id in enumerate(unique_ids):
                    raw = trajectories.get(trajectory_id)
                    if raw is None:
                        raise SupermemoryAdapterError(
                            f"Missing trajectory {trajectory_id} in trajectories.jsonl"
                        )
                    prepared = prepare_trajectory_insert(
                        raw, trajectories_root_dir=data_root
                    )
                    context = ApproachContext(
                        trajectory_id=trajectory_id,
                        trajectory_order=order,
                        tier=args.tier,
                        domain=domain,
                        simplified_trajectory=ApproachContext.freeze(
                            dict(prepared.simplified)
                        ),
                        screenshot_paths=tuple(
                            str(p) for p in prepared.screenshot_sources
                        ),
                        data_root=str(data_root),
                    )
                    plan = approach.plan(raw, context)
                    validated = validate_document_plan(
                        plan,
                        approach=approach,
                        trajectory=raw,
                        context=context,
                        config=config,
                    )
                    physical = build_physical_plan(
                        validated, max_document_chars=config.max_document_chars
                    )
                    stats["logical_documents"] += len(validated.documents)
                    stats["physical_parts"] += len(physical.parts)
                    for doc in validated.documents:
                        doc_chars = len(doc.spec.content)
                        stats["total_content_chars"] += doc_chars
                        if doc_chars > stats["largest_logical_document_chars"]:
                            stats["largest_logical_document_chars"] = doc_chars
                            stats["largest_logical_document_id"] = (
                                f"{trajectory_id}:{doc.spec.logical_document_id}"
                            )
                    stats["documents_requiring_split"] += len(physical.split_records)
                    stats["split_details"].extend(
                        {**record, "trajectory_id": trajectory_id}
                        for record in physical.split_records
                    )
                    for screenshot in prepared.screenshot_sources:
                        stats["screenshot_count"] += 1
                        try:
                            stats["screenshot_bytes"] += screenshot.stat().st_size
                        except OSError:
                            pass
                identity = compute_run_identity(
                    config,
                    tier=args.tier,
                    domain=domain,
                    ordered_trajectory_ids=unique_ids,
                    approach_name=approach.name,
                    approach_version=approach.version,
                    approach_source_hash=source_hash,
                )
            except SupermemoryAdapterError as exc:
                errors.append(f"{domain}: {exc}")
            stats["estimated_tokens_chars_div_4"] = stats["total_content_chars"] // 4
            if identity is not None:
                stats["run_fingerprint"] = identity.run_fingerprint
                stats["container_tag"] = identity.container_tag
                stats["haystack_hash"] = identity.haystack_hash
            domain_stats["haystacks"].append(stats)

        domain_stats["total_physical_parts"] = sum(
            h["physical_parts"] for h in domain_stats["haystacks"]
        )
        domain_stats["total_content_chars"] = sum(
            h["total_content_chars"] for h in domain_stats["haystacks"]
        )
        domain_stats["estimated_reader_requests"] = domain_stats["question_count"]
        domain_stats["estimated_llm_evaluator_requests"] = domain_stats[
            "llm_evaluator_questions"
        ]
        report["per_domain"][domain] = domain_stats

    report["errors"] = errors
    report["notes"] = [
        "estimated_tokens uses chars/4; the harness measures real tokens with the official processor",
        "minimum indexing time depends on live service latency; measure it with scripts/supermemory_preflight.py",
        "Medium ingestion additionally requires SUPERMEMORY_CONFIRM_MEDIUM=yes on the run wrapper",
    ]

    output_path = (
        Path(args.output)
        if args.output
        else REPO_ROOT / "supermemory_runs" / f"dry_run_{args.tier}.json"
    )
    atomic_write_json(output_path, report)

    print(f"Dry-run report written to {output_path}")
    for domain, stats in report["per_domain"].items():
        print(
            f"  {domain}: questions={stats['question_count']} "
            f"unique_haystacks={stats['unique_haystacks']} "
            f"parts={stats['total_physical_parts']} "
            f"chars={stats['total_content_chars']:,}"
        )
    if errors:
        print(f"  ERRORS ({len(errors)}):")
        for error in errors[:10]:
            print(f"    - {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
