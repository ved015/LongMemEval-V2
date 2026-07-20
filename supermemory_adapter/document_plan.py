"""Generic document-plan validation (plan section 9.3).

Before anything is uploaded, the shared validator confirms the plan is
deterministic, internally consistent, and expressible by the configured
metadata-filter semantics. Information-retention checks differ by approach,
so each approach declares its own invariants; this module only enforces the
approach-independent contract.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .approaches import RESERVED_METADATA_KEYS
from .approaches.base import ApproachContext, DocumentPlan, DocumentSpec, TrajectoryConversionApproach
from .config import SupermemoryAdapterConfig
from .errors import PlanValidationError
from .manifests import canonical_json, sha256_hex, stable_hash

METADATA_KEY_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]+$")
METADATA_KEY_MAX_CHARS = 100
METADATA_VALUE_MAX_CHARS = 1024
LOGICAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]+$")


@dataclass(frozen=True)
class ValidatedDocument:
    """A logical document that passed validation, in topological order."""

    spec: DocumentSpec
    document_ordinal: int
    content_hash: str
    depends_on_ordinals: tuple[int, ...]


@dataclass(frozen=True)
class ValidatedPlan:
    trajectory_id: str
    plan_hash: str
    documents: tuple[ValidatedDocument, ...]
    batch_upload: bool
    context_from_previous_trajectory: bool
    declared_invariants: tuple[str, ...]


def _fail(trajectory_id: str, message: str) -> None:
    raise PlanValidationError(f"[trajectory {trajectory_id}] {message}")


def _validate_metadata(trajectory_id: str, logical_id: str, metadata: Mapping[str, Any]) -> None:
    for key, value in metadata.items():
        if not isinstance(key, str) or not key:
            _fail(trajectory_id, f"{logical_id}: metadata keys must be non-empty strings")
        if key in RESERVED_METADATA_KEYS:
            _fail(
                trajectory_id,
                f"{logical_id}: metadata key {key!r} is reserved for shared "
                "infrastructure; use the typed DocumentSpec fields instead",
            )
        if len(key) > METADATA_KEY_MAX_CHARS or not METADATA_KEY_PATTERN.match(key):
            _fail(
                trajectory_id,
                f"{logical_id}: metadata key {key!r} must match [a-zA-Z0-9_.-]+ "
                f"and be <= {METADATA_KEY_MAX_CHARS} chars",
            )
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            continue
        if isinstance(value, str):
            if len(value) > METADATA_VALUE_MAX_CHARS:
                _fail(
                    trajectory_id,
                    f"{logical_id}: metadata value for {key!r} exceeds "
                    f"{METADATA_VALUE_MAX_CHARS} chars",
                )
            continue
        if isinstance(value, (list, tuple)):
            if not all(isinstance(item, str) for item in value):
                _fail(
                    trajectory_id,
                    f"{logical_id}: metadata array for {key!r} must contain only strings",
                )
            if any(len(item) > METADATA_VALUE_MAX_CHARS for item in value):
                _fail(
                    trajectory_id,
                    f"{logical_id}: metadata array value for {key!r} exceeds "
                    f"{METADATA_VALUE_MAX_CHARS} chars",
                )
            continue
        _fail(
            trajectory_id,
            f"{logical_id}: metadata value for {key!r} has unsupported type "
            f"{type(value).__name__} (allowed: str, int, float, bool, list[str])",
        )


def _topological_order(
    trajectory_id: str,
    documents: tuple[DocumentSpec, ...],
) -> list[int]:
    """Deterministic topological order: declared order is the tiebreak."""
    index_by_id = {doc.logical_document_id: idx for idx, doc in enumerate(documents)}
    in_degree = [0] * len(documents)
    dependents: dict[int, list[int]] = {idx: [] for idx in range(len(documents))}
    for idx, doc in enumerate(documents):
        for dep in doc.depends_on:
            dep_idx = index_by_id[dep]
            in_degree[idx] += 1
            dependents[dep_idx].append(idx)
    ready = sorted(idx for idx, degree in enumerate(in_degree) if degree == 0)
    order: list[int] = []
    while ready:
        idx = ready.pop(0)
        order.append(idx)
        newly_ready: list[int] = []
        for dependent in dependents[idx]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                newly_ready.append(dependent)
        ready = sorted(set(ready) | set(newly_ready))
    if len(order) != len(documents):
        cyclic = [
            documents[idx].logical_document_id
            for idx, degree in enumerate(in_degree)
            if degree > 0
        ]
        _fail(trajectory_id, f"dependency graph contains a cycle involving: {cyclic}")
    return order


def validate_document_plan(
    plan: DocumentPlan,
    *,
    approach: TrajectoryConversionApproach,
    trajectory: Mapping[str, Any],
    context: ApproachContext,
    config: SupermemoryAdapterConfig,
    check_determinism: bool = True,
) -> ValidatedPlan:
    trajectory_id = context.trajectory_id
    if plan.trajectory_id != trajectory_id:
        _fail(
            trajectory_id,
            f"plan.trajectory_id {plan.trajectory_id!r} does not match context",
        )
    if not plan.documents:
        _fail(trajectory_id, "plan contains no documents")
    if not isinstance(plan.batch_upload, bool):
        _fail(trajectory_id, "plan.batch_upload must be a boolean")
    if not isinstance(plan.context_from_previous_trajectory, bool):
        _fail(
            trajectory_id,
            "plan.context_from_previous_trajectory must be a boolean",
        )
    if plan.batch_upload and any(doc.depends_on for doc in plan.documents):
        _fail(
            trajectory_id,
            "batch-upload plans cannot declare intra-trajectory document dependencies",
        )

    # Unique, well-formed logical IDs
    seen_ids: set[str] = set()
    for doc in plan.documents:
        logical_id = doc.logical_document_id
        if not isinstance(logical_id, str) or not logical_id:
            _fail(trajectory_id, "logical_document_id must be a non-empty string")
        if not LOGICAL_ID_PATTERN.match(logical_id):
            _fail(
                trajectory_id,
                f"logical_document_id {logical_id!r} must match [A-Za-z0-9_.:-]+",
            )
        if logical_id in seen_ids:
            _fail(trajectory_id, f"duplicate logical_document_id {logical_id!r}")
        seen_ids.add(logical_id)

    # Dependencies resolve; content non-empty; metadata types; attachments
    for doc in plan.documents:
        logical_id = doc.logical_document_id
        for dep in doc.depends_on:
            if dep not in seen_ids:
                _fail(
                    trajectory_id,
                    f"{logical_id}: depends_on references unknown id {dep!r}",
                )
            if dep == logical_id:
                _fail(trajectory_id, f"{logical_id}: document depends on itself")
        if len(doc.depends_on) != len(set(doc.depends_on)):
            _fail(trajectory_id, f"{logical_id}: duplicate entries in depends_on")
        if len(doc.depends_on) > 1 and not config.allow_multi_predecessor:
            _fail(
                trajectory_id,
                f"{logical_id}: declares {len(doc.depends_on)} predecessors but "
                "allow_multi_predecessor is false. Enable it only after the "
                "preflight confirms array-valued filterByMetadata semantics.",
            )
        if not isinstance(doc.content, str) or not doc.content.strip():
            _fail(trajectory_id, f"{logical_id}: content must be a non-empty string")
        _validate_metadata(trajectory_id, logical_id, doc.metadata)
        if doc.state_index is not None and (
            not isinstance(doc.state_index, int) or doc.state_index < 0
        ):
            _fail(trajectory_id, f"{logical_id}: state_index must be an int >= 0")
        if doc.step is not None and (not isinstance(doc.step, int) or doc.step < 0):
            _fail(trajectory_id, f"{logical_id}: step must be an int >= 0")
        for attachment in doc.local_attachment_paths:
            if not Path(attachment).exists():
                _fail(
                    trajectory_id,
                    f"{logical_id}: local attachment path does not exist: {attachment}",
                )
        if doc.screenshot_path is not None and not Path(doc.screenshot_path).exists():
            _fail(
                trajectory_id,
                f"{logical_id}: screenshot path does not exist: {doc.screenshot_path}",
            )

    # No unexplained duplicate content
    content_hashes: dict[str, str] = {}
    for doc in plan.documents:
        digest = sha256_hex(doc.content)
        earlier = content_hashes.get(digest)
        if earlier is not None and not doc.allow_duplicate_content:
            _fail(
                trajectory_id,
                f"{doc.logical_document_id}: content is byte-identical to "
                f"{earlier} and allow_duplicate_content is not set",
            )
        content_hashes.setdefault(digest, doc.logical_document_id)

    order = _topological_order(trajectory_id, plan.documents)

    # Determinism: a second plan() call must produce a byte-identical plan.
    if check_determinism:
        replanned = approach.plan(trajectory, context)
        if canonical_json(replanned.canonical_payload()) != canonical_json(
            plan.canonical_payload()
        ):
            _fail(
                trajectory_id,
                f"approach {approach.name!r} is non-deterministic: two plan() "
                "calls over the same trajectory produced different plans",
            )

    ordinal_by_index = {doc_index: ordinal for ordinal, doc_index in enumerate(order)}
    index_by_id = {
        doc.logical_document_id: idx for idx, doc in enumerate(plan.documents)
    }
    validated_documents: list[ValidatedDocument] = []
    for ordinal, doc_index in enumerate(order):
        spec = plan.documents[doc_index]
        validated_documents.append(
            ValidatedDocument(
                spec=spec,
                document_ordinal=ordinal,
                content_hash=sha256_hex(spec.content),
                depends_on_ordinals=tuple(
                    sorted(ordinal_by_index[index_by_id[dep]] for dep in spec.depends_on)
                ),
            )
        )

    return ValidatedPlan(
        trajectory_id=trajectory_id,
        plan_hash=stable_hash(plan.canonical_payload()),
        documents=tuple(validated_documents),
        batch_upload=plan.batch_upload,
        context_from_previous_trajectory=plan.context_from_previous_trajectory,
        declared_invariants=tuple(plan.declared_invariants)
        or tuple(approach.declared_invariants()),
    )
