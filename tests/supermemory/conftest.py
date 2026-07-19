"""Shared fixtures: a fake Supermemory service and a test conversion approach.

The fake client implements the exact client surface the ingestion engine and
search runner consume, backed by an in-memory dict, so idempotency,
interruption/resume, and dependency scoping are provable offline.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from supermemory_adapter.approaches import (  # noqa: E402
    ApproachContext,
    DocumentPlan,
    DocumentSpec,
    TrajectoryConversionApproach,
    register_approach,
)


class FakeTimeoutError(Exception):
    pass


class FakeSupermemoryClient:
    """In-memory stand-in for SupermemoryClient.

    Behavior knobs:
      - ``polls_until_done``: number of get_document calls per doc before the
        stored status flips from "indexing" to "done".
      - ``fail_upload_at``: raise on the Nth add_document call (1-based) —
        AFTER the server stored the document (ambiguous-timeout simulation)
        when ``ambiguous`` is True, BEFORE storing otherwise.
    """

    def __init__(
        self,
        *,
        polls_until_done: int = 1,
        fail_upload_at: int | None = None,
        ambiguous: bool = False,
        search_response: dict | None = None,
    ) -> None:
        self.documents: dict[str, dict[str, Any]] = {}
        self.add_calls = 0
        self.get_calls = 0
        self.search_calls = 0
        self.last_search_kwargs: dict[str, Any] | None = None
        self.delete_calls = 0
        self.polls_until_done = polls_until_done
        self.fail_upload_at = fail_upload_at
        self.ambiguous = ambiguous
        self.search_response = search_response or {"results": [], "total": 0, "timing": 1}
        self.upload_order: list[str] = []
        self._lock = threading.Lock()
        self._poll_counts: dict[str, int] = {}

    @property
    def request_count(self) -> int:
        return self.add_calls + self.get_calls + self.search_calls + self.delete_calls

    @property
    def limiter_snapshot(self) -> dict[str, int]:
        return {
            "configured_cap": 1,
            "effective_cap": 1,
            "in_flight": 0,
            "peak_in_flight": 1 if self.request_count else 0,
            "throttle_events": 0,
        }

    def close(self) -> None:
        return None

    # ------------------------------------------------------------------

    def add_document(
        self,
        *,
        content: str,
        container_tag: str,
        custom_id: str,
        metadata: Mapping[str, Any],
        filter_by_metadata: Mapping[str, Any] | None = None,
        dreaming: str | None = None,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.add_calls += 1
            should_fail = (
                self.fail_upload_at is not None and self.add_calls == self.fail_upload_at
            )
            if should_fail and not self.ambiguous:
                raise FakeTimeoutError("simulated transport failure before store")
            existing = self.documents.get(custom_id)
            if existing is not None and existing["content"] == content:
                # customId dedup: same content -> skip, return existing id
                return {"id": existing["remote_id"], "status": existing["status"]}
            remote_id = f"remote-{len(self.documents)}-{custom_id[:12]}"
            self.documents[custom_id] = {
                "remote_id": remote_id,
                "content": content,
                "container_tag": container_tag,
                "metadata": dict(metadata),
                "filter_by_metadata": (
                    dict(filter_by_metadata) if filter_by_metadata else None
                ),
                "dreaming": dreaming,
                "status": "queued",
            }
            self.upload_order.append(custom_id)
            if should_fail and self.ambiguous:
                raise FakeTimeoutError("simulated timeout after server stored doc")
            return {"id": remote_id, "status": "queued"}

    def get_document(self, doc_id_or_custom_id: str) -> dict[str, Any] | None:
        with self._lock:
            self.get_calls += 1
            doc = self.documents.get(doc_id_or_custom_id)
            if doc is None:
                return None
            count = self._poll_counts.get(doc_id_or_custom_id, 0) + 1
            self._poll_counts[doc_id_or_custom_id] = count
            if doc["status"] not in ("done", "failed") and count >= self.polls_until_done:
                doc["status"] = "done"
            return {
                "id": doc["remote_id"],
                "customId": doc_id_or_custom_id,
                "status": doc["status"],
                "metadata": doc["metadata"],
            }

    def list_documents_by_custom_ids(
        self,
        custom_ids: Sequence[str],
        *,
        container_tag: str | None = None,
    ) -> list[dict[str, Any]]:
        out = []
        with self._lock:
            for custom_id in custom_ids:
                doc = self.documents.get(custom_id)
                if doc is None:
                    continue
                out.append(
                    {
                        "id": doc["remote_id"],
                        "customId": custom_id,
                        "status": doc["status"],
                        "metadata": doc["metadata"],
                        "memoryEntries": [{"memory": "m"}]
                        if len(doc["content"]) > 50
                        else [],
                    }
                )
        return out

    def search_v4(self, **kwargs: Any) -> dict[str, Any]:
        self.search_calls += 1
        self.last_search_kwargs = dict(kwargs)
        return self.search_response

    def delete_document(self, doc_id_or_custom_id: str) -> None:
        with self._lock:
            self.delete_calls += 1
            self.documents.pop(doc_id_or_custom_id, None)


@register_approach
class ChainedStatesTestApproach(TrajectoryConversionApproach):
    """State-by-state chained plan used only by the offline test suite."""

    name = "test_chained_states"
    version = 1

    def plan(
        self, trajectory: Mapping[str, Any], context: ApproachContext
    ) -> DocumentPlan:
        states = context.simplified_trajectory["states"]
        documents = []
        previous = None
        for state in states:
            idx = int(state["state_index"])
            logical_id = f"state-{idx:04d}"
            documents.append(
                DocumentSpec(
                    logical_document_id=logical_id,
                    content=(
                        f"Goal: {context.simplified_trajectory['goal']}\n"
                        f"URL: {state['url']}\nAction: {state.get('action')}\n\n"
                        f"{state['text']}"
                    ),
                    depends_on=(previous,) if previous else (),
                    document_type="state",
                    state_index=idx,
                    step=int(state["step"]),
                    screenshot_path=(
                        context.screenshot_paths[idx]
                        if idx < len(context.screenshot_paths)
                        else None
                    ),
                )
            )
            previous = logical_id
        return DocumentPlan(
            trajectory_id=context.trajectory_id,
            documents=tuple(documents),
            declared_invariants=("one document per state, causally chained",),
        )


def make_raw_trajectory(
    trajectory_id: str, *, screenshot_dir: Path, num_states: int = 3
) -> dict[str, Any]:
    states = []
    for idx in range(num_states):
        screenshot = screenshot_dir / f"{trajectory_id}-{idx}.png"
        if not screenshot.exists():
            screenshot.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        states.append(
            {
                "url": f"https://example.test/{trajectory_id}/page{idx}",
                "action": f"click('btn{idx}')" if idx else None,
                "thought": f"thinking {idx}",
                "accessibility_tree": (
                    f"[a{idx}] link 'Page {idx} of {trajectory_id}'\n"
                    f"[b{idx}] button 'Submit {idx}'"
                ),
                "screenshot": str(screenshot),
                "step": idx,
            }
        )
    return {
        "id": trajectory_id,
        "goal": f"Goal of {trajectory_id}",
        "outcome": "success",
        "start_url": states[0]["url"],
        "states": states,
    }


@pytest.fixture()
def screenshot_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "screenshots"
    directory.mkdir()
    return directory


@pytest.fixture()
def fake_client() -> FakeSupermemoryClient:
    return FakeSupermemoryClient()
