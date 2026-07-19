"""Search normalization, query caching, and the official Memory backend."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from supermemory_adapter.checkpoint import CheckpointStore
from supermemory_adapter.config import SupermemoryAdapterConfig, compute_run_identity
from supermemory_adapter.retrieval import SearchRunner, normalize_results
from supermemory_adapter.context import build_memory_context
from supermemory_adapter.errors import ConfigurationError
from supermemory_adapter.manifests import atomic_write_json, utc_now_iso
from supermemory_adapter.preflight_gate import validate_preflight_gate

from conftest import FakeSupermemoryClient, make_raw_trajectory


def make_config(**overrides) -> SupermemoryAdapterConfig:
    params = {"approach": "test_chained_states"}
    params.update(overrides)
    return SupermemoryAdapterConfig.from_memory_params(params)


SAMPLE_RESPONSE = {
    "results": [
        {
            "id": "mem-1",
            "memory": "The settings page has a Timezone selector.",
            "similarity": 0.91,
            "updatedAt": "2026-01-01T00:00:00Z",
            "metadata": {"trajectoryId": "traj-00", "stateIndex": 2},
            "chunks": [
                {"content": "chunk A", "documentId": "d1", "position": 0, "score": 0.8},
                {"content": "chunk B", "documentId": "d1", "position": 1, "score": 0.7},
            ],
            "documents": [
                {
                    "id": "d1",
                    "createdAt": "x",
                    "updatedAt": "x",
                    "summary": "Summary of doc one",
                    "metadata": {"screenshotPath": "/nonexistent/shot.png"},
                }
            ],
        },
        {
            "id": "chunk-2",
            "chunk": "chunk A",  # duplicate content -> deduped
            "similarity": 0.5,
            "updatedAt": "x",
            "metadata": None,
        },
        {
            "id": "mem-3",
            "memory": "",
            "chunk": "unique chunk C",
            "similarity": 0.4,
            "updatedAt": "x",
            "metadata": {"trajectoryId": "traj-01"},
        },
    ],
    "total": 3,
    "timing": 12,
}


def test_normalize_results_order_dedup_provenance() -> None:
    evidence, stats = normalize_results(SAMPLE_RESPONSE, include_summaries=True)
    assert stats["result_count"] == 3
    assert stats["chunks_deduplicated"] == 1
    assert [item.rank for item in evidence] == [0, 2]  # rank-1 result fully deduped
    first = evidence[0]
    assert first.memory_text == "The settings page has a Timezone selector."
    assert first.chunk_texts == ("chunk A", "chunk B")
    assert first.document_summaries == ("Summary of doc one",)
    assert first.trajectory_id == "traj-00"
    assert first.state_index == 2
    assert first.screenshot_path == "/nonexistent/shot.png"
    second = evidence[1]
    assert second.memory_text is None
    assert second.chunk_texts == ("unique chunk C",)


def test_build_memory_context_text_and_images(tmp_path: Path) -> None:
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"fake")
    response = {
        "results": [
            {
                "id": "m1",
                "memory": "memory text",
                "similarity": 0.9,
                "updatedAt": "x",
                "metadata": {
                    "trajectoryId": "t1",
                    "stateIndex": 1,
                    "screenshotPath": str(shot),
                },
            },
            {
                "id": "m2",
                "memory": "second memory",
                "similarity": 0.8,
                "updatedAt": "x",
                "metadata": {"screenshotPath": "/missing/file.png"},
            },
        ]
    }
    evidence, _ = normalize_results(response, include_summaries=True)
    items, stats = build_memory_context(
        evidence,
        include_images=True,
        screenshot_resolver=lambda p: p if Path(p).exists() else None,
    )
    kinds = [item["type"] for item in items]
    assert kinds == ["text", "image", "text"]
    assert items[1]["value"] == str(shot)
    assert stats["screenshots_attached"] == 1
    assert stats["screenshots_unresolved"] == 1
    assert "[Retrieved evidence 1] trajectory=t1 state=1" in items[0]["value"]


def test_search_runner_measures_and_caches(tmp_path: Path) -> None:
    config = make_config()
    identity = compute_run_identity(
        config,
        tier="small",
        domain="web",
        ordered_trajectory_ids=["t1"],
        approach_name="test_chained_states",
        approach_version=1,
        approach_source_hash="h",
    )
    store = CheckpointStore(tmp_path / "cp.sqlite3")
    client = FakeSupermemoryClient(search_response=SAMPLE_RESPONSE)
    runner = SearchRunner(
        client=client,
        store=store,
        config=config,
        identity=identity,
        artifacts_dir=tmp_path / "queries",
    )
    outcome1 = runner.run(question_id="q1", query_text="where is the timezone selector?")
    assert not outcome1.cache_hit
    assert client.search_calls == 1
    assert outcome1.context_items
    assert client.last_search_kwargs is not None
    assert client.last_search_kwargs["search_mode"] == "hybrid"
    assert "chunks" not in client.last_search_kwargs["include"]
    raw_artifact = json.loads((tmp_path / "queries" / "q1.raw.json").read_text())
    assert raw_artifact["raw_response"]["total"] == 3
    assert raw_artifact["duration_seconds"] >= 0

    # Second call: served from cache with the ORIGINAL duration, no new search.
    outcome2 = runner.run(question_id="q1", query_text="where is the timezone selector?")
    assert outcome2.cache_hit
    assert client.search_calls == 1
    assert outcome2.context_items == outcome1.context_items
    assert outcome2.duration_seconds == pytest.approx(
        outcome1.duration_seconds, rel=0.01
    )

    # Changed query text -> different fingerprint -> fresh search.
    runner.run(question_id="q1", query_text="a different question?")
    assert client.search_calls == 2
    store.close()


def test_normalize_results_can_exclude_hybrid_chunks() -> None:
    evidence, stats = normalize_results(
        SAMPLE_RESPONSE,
        include_summaries=True,
        include_chunks=False,
    )
    assert [item.rank for item in evidence] == [0]
    assert evidence[0].memory_text == "The settings page has a Timezone selector."
    assert evidence[0].chunk_texts == ()
    assert stats["chunks_total"] == 0


def test_preflight_gate_matches_modern_hybrid_contract(tmp_path: Path) -> None:
    gate_path = tmp_path / "preflight_artifacts" / "latest_passed.json"
    report = {
        "artifact_schema_version": 2,
        "generated_at_utc": utc_now_iso(),
        "base_url": "https://api.supermemory.ai",
        "all_passed": True,
        "search_contract": {
            "search_mode": "hybrid",
            "deprecated_include_chunks": False,
            "standalone_chunks_expected": True,
        },
        "checks": [
            {
                "check": "search_limit_accepted",
                "ok": True,
                "requested_limit": 100,
            }
        ],
    }
    atomic_write_json(gate_path, report)
    accepted = validate_preflight_gate(
        repo_root=tmp_path,
        base_url="https://api.supermemory.ai/",
        required_search_limit=100,
        max_age_hours=24,
    )
    assert accepted["all_passed"] is True

    report["search_contract"]["deprecated_include_chunks"] = True
    atomic_write_json(gate_path, report)
    with pytest.raises(ConfigurationError, match="normal-hybrid"):
        validate_preflight_gate(
            repo_root=tmp_path,
            base_url="https://api.supermemory.ai",
            required_search_limit=100,
            max_age_hours=24,
        )


def test_memory_backend_end_to_end(tmp_path: Path, monkeypatch) -> None:
    from memory_modules.memory import MEMORY_TYPES

    SupermemoryMemory = MEMORY_TYPES["supermemory"]

    screenshot_dir = tmp_path / "shots"
    screenshot_dir.mkdir()
    fake_client = FakeSupermemoryClient(search_response=SAMPLE_RESPONSE)
    monkeypatch.setattr(
        SupermemoryMemory, "_open_client", lambda self: fake_client
    )

    params = {
        "approach": "test_chained_states",
        "tier": "small",
        "domain": "web",
        "workspace_dir": str(tmp_path / "workspace"),
        "trajectories_root_dir": str(screenshot_dir),
        "poll_interval_seconds": 0.001,
        "poll_interval_max_seconds": 0.002,
    }
    memory = SupermemoryMemory(dict(params))
    raws = [
        make_raw_trajectory(f"traj-{i:02d}", screenshot_dir=screenshot_dir)
        for i in range(2)
    ]
    for raw in raws:
        memory.insert(raw)
    memory.insert(raws[0])  # duplicate insert is a no-op

    memory.set_query_context(question_id="q42", question_type="static-environment",
                             question_item={})
    try:
        items = memory.query("where is the timezone selector?")
    finally:
        memory.clear_query_context()
    assert items
    assert all(item["type"] in ("text", "image") for item in items)
    assert fake_client.add_calls == 6  # 2 trajectories x 3 states
    diagnostics = memory.post_query_hook(
        query="where is the timezone selector?", query_image=None, memory_context=items
    )
    assert diagnostics and diagnostics["supermemory"]["cache_hit"] is False

    # save -> load roundtrip
    save_dir = tmp_path / "saved_state"
    memory.save_memory(save_dir)
    loaded = SupermemoryMemory(dict(params))
    monkeypatch.setattr(loaded, "_open_client", lambda: fake_client)
    loaded._load_backend(save_dir)
    loaded.set_query_context(question_id="q42", question_type="static-environment",
                             question_item={})
    try:
        cached_items = loaded.query("where is the timezone selector?")
    finally:
        loaded.clear_query_context()
    assert cached_items == items
    # Served from the copied query cache: no new remote search.
    assert fake_client.search_calls == 1

    memory._store.close()
    loaded._store.close()


def test_backend_reconcile_rejects_changed_config(tmp_path: Path) -> None:
    from memory_modules.memory import MEMORY_TYPES
    from supermemory_adapter.errors import FingerprintMismatchError

    SupermemoryMemory = MEMORY_TYPES["supermemory"]

    saved = {
        "memory_type": "supermemory",
        "memory_params": {
            "approach": "test_chained_states",
            "tier": "small",
            "domain": "web",
            "workspace_dir": "/old/path",
            "search_limit": 100,
        },
    }
    requested_same = {
        "memory_type": "supermemory",
        "memory_params": {
            "approach": "test_chained_states",
            "tier": "small",
            "domain": "web",
            "workspace_dir": "/new/path",  # machine-local path may differ
            "search_limit": 100,
        },
    }
    result = SupermemoryMemory.reconcile_loaded_memory_config(saved, requested_same)
    assert result["memory_params"]["approach"] == "test_chained_states"

    # A partial requested config with only defaults omitted still matches a
    # fully-serialized saved config (defaults are materialized on both sides).
    requested_partial = {
        "memory_type": "supermemory",
        "memory_params": {
            "approach": "test_chained_states",
            "tier": "small",
            "domain": "web",
        },
    }
    saved_full = {
        "memory_type": "supermemory",
        "memory_params": {
            "approach": "test_chained_states",
            "tier": "small",
            "domain": "web",
            **{
                k: v
                for k, v in __import__(
                    "supermemory_adapter.config", fromlist=["SupermemoryAdapterConfig"]
                ).SupermemoryAdapterConfig.from_memory_params(
                    {"approach": "test_chained_states"}
                ).to_memory_params().items()
            },
        },
    }
    result = SupermemoryMemory.reconcile_loaded_memory_config(
        saved_full, requested_partial
    )
    assert result["memory_params"]["approach"] == "test_chained_states"

    requested_changed = {
        "memory_type": "supermemory",
        "memory_params": {
            "approach": "test_chained_states",
            "tier": "small",
            "domain": "web",
            "search_limit": 50,
        },
    }
    with pytest.raises(FingerprintMismatchError, match="search_limit"):
        SupermemoryMemory.reconcile_loaded_memory_config(saved, requested_changed)
