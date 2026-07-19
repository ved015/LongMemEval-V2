"""Splitter losslessness, plan validation, and fingerprint stability."""

from __future__ import annotations

from pathlib import Path

import pytest

from supermemory_adapter.approaches import ApproachContext, DocumentPlan, DocumentSpec
from supermemory_adapter.config import (
    SupermemoryAdapterConfig,
    compute_run_identity,
    custom_id_for_part,
)
from supermemory_adapter.document_plan import validate_document_plan
from supermemory_adapter.errors import PlanValidationError
from supermemory_adapter.splitter import build_physical_plan, split_content

from conftest import ChainedStatesTestApproach, make_raw_trajectory

from memory_modules.trajectory_store import prepare_trajectory_insert


def make_config(**overrides) -> SupermemoryAdapterConfig:
    params = {"approach": "test_chained_states"}
    params.update(overrides)
    return SupermemoryAdapterConfig.from_memory_params(params)


def build_context(raw, screenshot_dir: Path, order: int = 0) -> ApproachContext:
    prepared = prepare_trajectory_insert(raw, trajectories_root_dir=screenshot_dir)
    return ApproachContext(
        trajectory_id=raw["id"],
        trajectory_order=order,
        tier="small",
        domain="web",
        simplified_trajectory=ApproachContext.freeze(dict(prepared.simplified)),
        screenshot_paths=tuple(str(p) for p in prepared.screenshot_sources),
        data_root=str(screenshot_dir),
    )


# ----------------------------------------------------------------------
# Splitter


@pytest.mark.parametrize(
    "content",
    [
        "short",
        "a" * 5000,
        ("paragraph one\n\n" * 400) + "tail",
        ("word " * 3000).strip(),
        "über-ünïcode 漢字テスト🎉 " * 500,
        "\n".join(f"line {i}" for i in range(2000)),
        "x" * 1001,  # exactly one char over
    ],
)
def test_split_content_reassembles_exactly(content: str) -> None:
    parts = split_content(content, 1000)
    assert "".join(parts) == content
    assert all(len(part) <= 1000 for part in parts)
    assert all(part for part in parts)


def test_split_content_deterministic() -> None:
    content = ("paragraph\n\nmore text here " * 300).strip()
    assert split_content(content, 777) == split_content(content, 777)


def test_physical_plan_split_parts_chain(screenshot_dir: Path) -> None:
    raw = make_raw_trajectory("traj-split", screenshot_dir=screenshot_dir, num_states=1)
    # Inflate the single state's content so it must split.
    raw["states"][0]["accessibility_tree"] = "big content block\n" * 500
    approach = ChainedStatesTestApproach()
    context = build_context(raw, screenshot_dir)
    config = make_config(max_document_chars=1000)
    plan = approach.plan(raw, context)
    validated = validate_document_plan(
        plan, approach=approach, trajectory=raw, context=context, config=config
    )
    physical = build_physical_plan(validated, max_document_chars=1000)
    assert len(physical.split_records) == 1
    parts = physical.parts
    assert len(parts) > 1
    # Reassembly is exact.
    assert "".join(p.content for p in parts) == plan.documents[0].content
    # Parts chain serially by causal key.
    for i, part in enumerate(parts):
        assert part.part_index == i
        assert part.part_count == len(parts)
        if i == 0:
            assert part.previous_causal_keys == ()
        else:
            assert part.previous_causal_keys == (parts[i - 1].causal_key,)


def test_dependency_chain_crosses_split_boundaries(screenshot_dir: Path) -> None:
    raw = make_raw_trajectory("traj-chain", screenshot_dir=screenshot_dir, num_states=2)
    raw["states"][0]["accessibility_tree"] = "huge state zero\n" * 400
    approach = ChainedStatesTestApproach()
    context = build_context(raw, screenshot_dir)
    config = make_config(max_document_chars=1000)
    validated = validate_document_plan(
        approach.plan(raw, context),
        approach=approach,
        trajectory=raw,
        context=context,
        config=config,
    )
    physical = build_physical_plan(validated, max_document_chars=1000)
    doc0_parts = [p for p in physical.parts if p.document_ordinal == 0]
    doc1_parts = [p for p in physical.parts if p.document_ordinal == 1]
    # Doc 1's first part depends on doc 0's LAST part.
    assert doc1_parts[0].previous_causal_keys == (doc0_parts[-1].causal_key,)


# ----------------------------------------------------------------------
# Plan validation


def _single_doc_plan(trajectory_id: str, **spec_overrides) -> DocumentPlan:
    spec = dict(
        logical_document_id="doc-0",
        content="some non-empty content",
    )
    spec.update(spec_overrides)
    return DocumentPlan(trajectory_id=trajectory_id, documents=(DocumentSpec(**spec),))


class _StaticApproach:
    name = "static"
    version = 1

    def __init__(self, plan: DocumentPlan) -> None:
        self._plan = plan

    def plan(self, trajectory, context):  # noqa: ANN001
        return self._plan

    def declared_invariants(self):
        return ()


def _context(trajectory_id: str = "t1") -> ApproachContext:
    return ApproachContext(
        trajectory_id=trajectory_id,
        trajectory_order=0,
        tier="small",
        domain="web",
        simplified_trajectory=ApproachContext.freeze({}),
        screenshot_paths=(),
    )


def _validate(plan: DocumentPlan, config=None):
    approach = _StaticApproach(plan)
    return validate_document_plan(
        plan,
        approach=approach,
        trajectory={},
        context=_context(plan.trajectory_id),
        config=config or make_config(),
    )


def test_rejects_duplicate_logical_ids() -> None:
    plan = DocumentPlan(
        trajectory_id="t1",
        documents=(
            DocumentSpec(logical_document_id="a", content="x1"),
            DocumentSpec(logical_document_id="a", content="x2"),
        ),
    )
    with pytest.raises(PlanValidationError, match="duplicate logical_document_id"):
        _validate(plan)


def test_rejects_unknown_dependency() -> None:
    plan = _single_doc_plan("t1", depends_on=("missing",))
    with pytest.raises(PlanValidationError, match="unknown id"):
        _validate(plan)


def test_rejects_cycle() -> None:
    plan = DocumentPlan(
        trajectory_id="t1",
        documents=(
            DocumentSpec(logical_document_id="a", content="x1", depends_on=("b",)),
            DocumentSpec(logical_document_id="b", content="x2", depends_on=("a",)),
        ),
    )
    with pytest.raises(PlanValidationError, match="cycle"):
        _validate(plan)


def test_rejects_reserved_metadata_key() -> None:
    plan = _single_doc_plan("t1", metadata={"causalKey": "boom"})
    with pytest.raises(PlanValidationError, match="reserved"):
        _validate(plan)


def test_rejects_empty_content() -> None:
    plan = _single_doc_plan("t1", content="   ")
    with pytest.raises(PlanValidationError, match="non-empty"):
        _validate(plan)


def test_rejects_unexplained_duplicate_content() -> None:
    plan = DocumentPlan(
        trajectory_id="t1",
        documents=(
            DocumentSpec(logical_document_id="a", content="same"),
            DocumentSpec(logical_document_id="b", content="same"),
        ),
    )
    with pytest.raises(PlanValidationError, match="byte-identical"):
        _validate(plan)


def test_allows_declared_duplicate_content() -> None:
    plan = DocumentPlan(
        trajectory_id="t1",
        documents=(
            DocumentSpec(logical_document_id="a", content="same"),
            DocumentSpec(
                logical_document_id="b", content="same", allow_duplicate_content=True
            ),
        ),
    )
    validated = _validate(plan)
    assert len(validated.documents) == 2


def test_rejects_multi_predecessor_without_flag() -> None:
    plan = DocumentPlan(
        trajectory_id="t1",
        documents=(
            DocumentSpec(logical_document_id="a", content="x1"),
            DocumentSpec(logical_document_id="b", content="x2"),
            DocumentSpec(
                logical_document_id="c", content="x3", depends_on=("a", "b")
            ),
        ),
    )
    with pytest.raises(PlanValidationError, match="allow_multi_predecessor"):
        _validate(plan)
    validated = _validate(plan, make_config(allow_multi_predecessor=True))
    assert validated.documents[2].depends_on_ordinals == (0, 1)


def test_rejects_nondeterministic_approach() -> None:
    class FlippingApproach:
        name = "flipper"
        version = 1

        def __init__(self) -> None:
            self.calls = 0

        def plan(self, trajectory, context):  # noqa: ANN001
            self.calls += 1
            return _single_doc_plan("t1", content=f"content-{self.calls}")

        def declared_invariants(self):
            return ()

    approach = FlippingApproach()
    plan = approach.plan({}, None)
    with pytest.raises(PlanValidationError, match="non-deterministic"):
        validate_document_plan(
            plan,
            approach=approach,
            trajectory={},
            context=_context(),
            config=make_config(),
        )


# ----------------------------------------------------------------------
# Fingerprints and identity


def test_run_fingerprint_stability_and_sensitivity() -> None:
    config = make_config()
    kwargs = dict(
        tier="small",
        domain="web",
        ordered_trajectory_ids=["t1", "t2", "t3"],
        approach_name="test_chained_states",
        approach_version=1,
        approach_source_hash="abc123",
    )
    a = compute_run_identity(config, **kwargs)
    b = compute_run_identity(config, **kwargs)
    assert a.run_fingerprint == b.run_fingerprint
    assert a.container_tag == b.container_tag
    assert a.container_tag.startswith("lme-v2-small-web-")

    # Order matters
    reordered = compute_run_identity(
        config, **{**kwargs, "ordered_trajectory_ids": ["t2", "t1", "t3"]}
    )
    assert reordered.run_fingerprint != a.run_fingerprint
    assert reordered.container_tag != a.container_tag

    # Search parameter changes the identity (plan section 8.1)
    changed = compute_run_identity(
        make_config(search_limit=50), **kwargs
    )
    assert changed.run_fingerprint != a.run_fingerprint

    # Approach source hash changes the identity
    changed_src = compute_run_identity(
        config, **{**kwargs, "approach_source_hash": "different"}
    )
    assert changed_src.run_fingerprint != a.run_fingerprint


def test_custom_id_valid_and_deterministic() -> None:
    import re

    cid1 = custom_id_for_part(
        run_fingerprint="f" * 64,
        trajectory_id="traj/with weird:chars",
        document_ordinal=3,
        part_index=1,
    )
    cid2 = custom_id_for_part(
        run_fingerprint="f" * 64,
        trajectory_id="traj/with weird:chars",
        document_ordinal=3,
        part_index=1,
    )
    assert cid1 == cid2
    assert re.fullmatch(r"[a-zA-Z0-9_:-]+", cid1)
    assert len(cid1) <= 100
    cid3 = custom_id_for_part(
        run_fingerprint="f" * 64,
        trajectory_id="traj/with weird:chars",
        document_ordinal=3,
        part_index=2,
    )
    assert cid3 != cid1
