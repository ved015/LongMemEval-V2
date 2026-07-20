#!/usr/bin/env python3
"""Live Supermemory capability preflight (plan section 18, Phase 1).

Runs a documented probe sequence against the exact account/environment that
will host the benchmark, using a dedicated scratch container:

 1. auth + raw document ingestion (POST /v3/documents with customId)
 2. customId idempotency: duplicate upload must not create a second document
 3. document status polling to a terminal state, with timing measurements
 4. memory-extraction visibility via POST /v3/documents/by-ids
 5. ingestion-time filterByMetadata acceptance (single causal key)
 6. array-valued filterByMetadata acceptance (multi-predecessor probe)
 7. V4 hybrid search visibility + time-from-done-to-searchable
 8. configured search limit acceptance
 9. zero-memory document handling (status done with no memories is not a failure)
10. cleanup (delete all probe documents)

Writes a redacted JSON artifact per run under preflight_artifacts/. The full
benchmark is blocked until this preflight demonstrates idempotent resume and
readiness (plan section 18).

Usage:
  python scripts/supermemory_preflight.py [--base-url ...] [--search-limit 100]
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from supermemory_adapter.client import SupermemoryClient  # noqa: E402
from supermemory_adapter.concurrency import RequestLimiter  # noqa: E402
from supermemory_adapter.config import load_dotenv_local  # noqa: E402
from supermemory_adapter.errors import (  # noqa: E402
    MissingSecretError,
    PermanentAPIError,
    SupermemoryAdapterError,
)
from supermemory_adapter.manifests import atomic_write_json, redact, utc_now_iso  # noqa: E402
from supermemory_adapter.preflight_gate import (  # noqa: E402
    LATEST_PASSED_PREFLIGHT,
    PREFLIGHT_ARTIFACT_SCHEMA_VERSION,
)
import os  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="SUPERMEMORY_API_KEY")
    parser.add_argument("--search-limit", type=int, default=100)
    parser.add_argument("--poll-timeout-seconds", type=float, default=600.0)
    parser.add_argument("--search-visibility-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--container-prefix", default="lme-v2-preflight")
    parser.add_argument("--keep-documents", action="store_true",
                        help="Skip cleanup (for manual inspection)")
    return parser.parse_args()


class Preflight:
    def __init__(self, args: argparse.Namespace) -> None:
        api_key = os.getenv(args.api_key_env)
        if not api_key:
            raise MissingSecretError(f"Missing {args.api_key_env}")
        base_url = args.base_url or os.getenv("SUPERMEMORY_BASE_URL") or "https://api.supermemory.ai"
        self.args = args
        self.client = SupermemoryClient(
            base_url=base_url,
            api_key=api_key,
            limiter=RequestLimiter(4),
            max_attempts=4,
        )
        self.session = uuid.uuid4().hex[:10]
        self.container = f"{args.container_prefix}-{self.session}"
        self.created_ids: list[str] = []
        self.checks: list[dict] = []
        self.base_url_recorded = base_url

    def record(self, name: str, ok: bool, **details: object) -> None:
        self.checks.append({"check": name, "ok": ok, **details})
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name} {details if not ok else ''}")

    def custom_id(self, suffix: str) -> str:
        return f"preflight-{self.session}-{suffix}"

    def add(self, suffix: str, content: str, *, metadata: dict | None = None,
            filter_by_metadata: dict | None = None) -> dict:
        cid = self.custom_id(suffix)
        response = self.client.add_document(
            content=content,
            container_tag=self.container,
            custom_id=cid,
            metadata={"benchmark": "longmemeval-v2-preflight", **(metadata or {})},
            filter_by_metadata=filter_by_metadata,
            dreaming="instant",
        )
        self.created_ids.append(cid)
        return response

    def poll_done(self, custom_id: str, timeout: float) -> tuple[str, float]:
        start = time.monotonic()
        while True:
            doc = self.client.get_document(custom_id)
            status = str(doc.get("status", "")) if doc else "absent"
            elapsed = time.monotonic() - start
            if status in ("done", "failed"):
                return status, elapsed
            if elapsed > timeout:
                return f"timeout({status})", elapsed
            time.sleep(min(5.0, 1.0 + elapsed / 10))

    # ------------------------------------------------------------------

    def run(self) -> dict:
        marker = f"zebra-fjord-{self.session}"

        # 1. ingestion + auth
        upload_started = time.monotonic()
        response = self.add(
            "doc1",
            f"Preflight probe document one. Unique marker: {marker}. "
            "The settings page of the admin console contains a Timezone selector.",
            metadata={"causalKey": f"pf:{self.session}:0:0", "stateIndex": 0},
        )
        upload_seconds = time.monotonic() - upload_started
        first_id = str(response.get("id"))
        self.record("ingest_document", bool(first_id), upload_seconds=upload_seconds,
                    initial_status=response.get("status"))

        # 2. idempotency: duplicate upload with same customId + content
        duplicate = self.add(
            "doc1",
            f"Preflight probe document one. Unique marker: {marker}. "
            "The settings page of the admin console contains a Timezone selector.",
            metadata={"causalKey": f"pf:{self.session}:0:0", "stateIndex": 0},
        )
        self.created_ids.pop()  # same customId; not a new doc
        remote_docs = self.client.list_documents_by_custom_ids(
            [self.custom_id("doc1")], container_tag=self.container
        )
        self.record(
            "custom_id_idempotency",
            len(remote_docs) == 1 and str(duplicate.get("id")) != "",
            documents_with_custom_id=len(remote_docs),
            duplicate_response_id=str(duplicate.get("id")),
            first_id=first_id,
        )

        # 3. document readiness timing
        status, to_done_seconds = self.poll_done(
            self.custom_id("doc1"), self.args.poll_timeout_seconds
        )
        self.record("document_readiness", status == "done",
                    terminal_status=status, seconds_to_done=to_done_seconds)

        # 4. memory extraction visibility
        docs = self.client.list_documents_by_custom_ids(
            [self.custom_id("doc1")], container_tag=self.container
        )
        memory_entries = None
        if docs:
            for field in ("memoryEntries", "memory_entries", "memories"):
                value = docs[0].get(field)
                if isinstance(value, list):
                    memory_entries = len(value)
                    break
        self.record("memory_entries_visible", memory_entries is not None,
                    memory_entry_count=memory_entries)

        # 5. single-key filterByMetadata on ingestion
        try:
            self.add(
                "doc2",
                f"Preflight probe document two referencing marker {marker}. "
                "The Timezone selector defaults to UTC after a reset.",
                metadata={"causalKey": f"pf:{self.session}:1:0", "stateIndex": 1},
                filter_by_metadata={"causalKey": f"pf:{self.session}:0:0"},
            )
            status2, _ = self.poll_done(self.custom_id("doc2"), self.args.poll_timeout_seconds)
            self.record("filter_by_metadata_single", status2 == "done",
                        terminal_status=status2)
        except SupermemoryAdapterError as exc:
            self.record("filter_by_metadata_single", False, error=str(exc)[:300])

        # 6. array-valued filterByMetadata (multi-predecessor probe)
        try:
            self.add(
                "doc3",
                f"Preflight probe document three referencing marker {marker}.",
                metadata={"causalKey": f"pf:{self.session}:2:0"},
                filter_by_metadata={
                    "causalKey": [
                        f"pf:{self.session}:0:0",
                        f"pf:{self.session}:1:0",
                    ]
                },
            )
            status3, _ = self.poll_done(self.custom_id("doc3"), self.args.poll_timeout_seconds)
            self.record("filter_by_metadata_array", status3 == "done",
                        terminal_status=status3,
                        note="acceptance only; OR semantics need account-level verification "
                             "before enabling allow_multi_predecessor")
        except SupermemoryAdapterError as exc:
            self.record("filter_by_metadata_array", False, error=str(exc)[:300])

        # 7. search visibility timing (from document done to searchable)
        visibility_started = time.monotonic()
        visible_after = None
        last_response: dict = {}
        while time.monotonic() - visibility_started < self.args.search_visibility_timeout_seconds:
            last_response = self.client.search_v4(
                q=f"What is the unique marker {marker}?",
                container_tag=self.container,
                limit=10,
                threshold=0.0,
                search_mode="hybrid",
                rerank=False,
                rewrite_query=False,
                # Normal V4 hybrid mode returns standalone memory and chunk
                # results. The deprecated include.chunks flag instead selects
                # the legacy memory-with-embedded-chunks response shape.
                include={"summaries": True, "documents": True},
            )
            if last_response.get("results"):
                visible_after = time.monotonic() - visibility_started
                break
            time.sleep(5.0)
        self.record("search_visibility", visible_after is not None,
                    seconds_from_done_to_visible=visible_after,
                    result_count=len(last_response.get("results") or []))

        # 8. configured search limit
        try:
            limit_response = self.client.search_v4(
                q="timezone selector settings",
                container_tag=self.container,
                limit=self.args.search_limit,
                threshold=0.0,
                search_mode="hybrid",
                rerank=False,
                rewrite_query=False,
                include={"summaries": True, "documents": True},
            )
            self.record("search_limit_accepted", True,
                        requested_limit=self.args.search_limit,
                        returned=len(limit_response.get("results") or []))
        except PermanentAPIError as exc:
            self.record("search_limit_accepted", False,
                        requested_limit=self.args.search_limit, error=str(exc)[:300])

        # 9. zero-memory document: terminal done without memories is not a failure
        self.add("doc4", "ok.", metadata={"causalKey": f"pf:{self.session}:3:0"})
        status4, _ = self.poll_done(self.custom_id("doc4"), self.args.poll_timeout_seconds)
        docs4 = self.client.list_documents_by_custom_ids(
            [self.custom_id("doc4")], container_tag=self.container
        )
        zero_memory_count = None
        if docs4:
            for field in ("memoryEntries", "memory_entries", "memories"):
                value = docs4[0].get(field)
                if isinstance(value, list):
                    zero_memory_count = len(value)
                    break
        self.record("zero_memory_document", status4 == "done",
                    terminal_status=status4, memory_entry_count=zero_memory_count)

        # 10. cleanup
        if not self.args.keep_documents:
            failures = 0
            for cid in self.created_ids:
                try:
                    self.client.delete_document(cid)
                except SupermemoryAdapterError:
                    failures += 1
            remaining = self.client.list_documents_by_custom_ids(
                self.created_ids, container_tag=self.container
            )
            self.record("cleanup", failures == 0 and not remaining,
                        delete_failures=failures, remaining=len(remaining))

        passed = all(check["ok"] for check in self.checks)
        return {
            "artifact_schema_version": PREFLIGHT_ARTIFACT_SCHEMA_VERSION,
            "generated_at_utc": utc_now_iso(),
            "base_url": self.base_url_recorded,
            "container_tag": self.container,
            "search_contract": {
                "search_mode": "hybrid",
                "deprecated_include_chunks": False,
                "standalone_chunks_expected": True,
            },
            "endpoints": {
                "ingest": "POST /v3/documents",
                "status": "GET /v3/documents/{customId}",
                "by_ids": "POST /v3/documents/documents/by-ids",
                "search": "POST /v4/search",
            },
            "checks": redact(self.checks),
            "all_passed": passed,
            "blockers": [c["check"] for c in self.checks if not c["ok"]],
        }


def main() -> None:
    load_dotenv_local(REPO_ROOT)
    args = parse_args()
    preflight = Preflight(args)
    try:
        report = preflight.run()
    finally:
        preflight.client.close()
    out_dir = REPO_ROOT / "preflight_artifacts"
    out_path = out_dir / f"preflight_{preflight.session}.json"
    atomic_write_json(out_path, report)
    print(f"\nPreflight report: {out_path}")
    if not report["all_passed"]:
        print(f"BLOCKED: failed checks: {report['blockers']}")
        sys.exit(1)
    atomic_write_json(out_dir / LATEST_PASSED_PREFLIGHT, report)
    print("All preflight checks passed. The benchmark ingestion gate is open.")


if __name__ == "__main__":
    main()
