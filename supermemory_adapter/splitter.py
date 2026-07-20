"""Lossless splitting of oversized logical documents (plan section 9.4).

Document size limits are an API concern and stay outside the approach. The
approach emits complete logical documents; this splitter adapts oversized ones
to the confirmed Supermemory limit without changing their semantics:

1. all source content is preserved in order;
2. parts get stable ``partIndex`` / ``partCount`` values;
3. each part gets a content hash;
4. the logical dependency relationship is preserved (parts chain serially;
   the first part inherits the logical document's predecessors);
5. exact reassembly is verified against the original logical document;
6. every split is exposed in dry-run and final manifests.

There is no silent truncation anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .document_plan import ValidatedDocument, ValidatedPlan
from .errors import SplitterError
from .manifests import sha256_hex

# Boundary preference order for choosing a cut point inside a window.
_BOUNDARY_MARKERS = ("\n\n", "\n", " ")


def split_content(content: str, max_chars: int) -> list[str]:
    """Split ``content`` into parts of at most ``max_chars`` characters.

    Cuts prefer paragraph, then line, then word boundaries near the limit,
    falling back to a hard cut. ``"".join(parts) == content`` always holds.
    """
    if max_chars < 1:
        raise SplitterError("max_chars must be >= 1")
    if len(content) <= max_chars:
        return [content]
    parts: list[str] = []
    remaining = content
    while len(remaining) > max_chars:
        window = remaining[: max_chars + 1]
        cut = -1
        for marker in _BOUNDARY_MARKERS:
            candidate = window.rfind(marker, max(1, max_chars // 2), max_chars + 1)
            if candidate > 0:
                cut = candidate + len(marker)
                break
        if cut <= 0 or cut > max_chars:
            cut = max_chars
        parts.append(remaining[:cut])
        remaining = remaining[cut:]
    if remaining:
        parts.append(remaining)
    if "".join(parts) != content:
        raise SplitterError("split reassembly mismatch (internal error)")
    if any(len(part) > max_chars for part in parts):
        raise SplitterError("split produced an oversized part (internal error)")
    if any(not part for part in parts):
        raise SplitterError("split produced an empty part (internal error)")
    return parts


@dataclass(frozen=True)
class PhysicalPart:
    """One uploadable part of a logical document."""

    trajectory_id: str
    logical_document_id: str
    document_ordinal: int
    part_index: int
    part_count: int
    content: str
    content_hash: str
    causal_key: str
    previous_causal_keys: tuple[str, ...]
    document_type: str
    state_index: int | None
    step: int | None
    screenshot_path: str | None
    approach_metadata: dict[str, Any]
    allow_parallel_upload: bool
    depends_on_ordinals: tuple[int, ...]


@dataclass(frozen=True)
class PhysicalPlan:
    trajectory_id: str
    plan_hash: str
    parts: tuple[PhysicalPart, ...]
    split_records: tuple[dict[str, Any], ...]
    batch_upload: bool
    context_from_previous_trajectory: bool
    declared_invariants: tuple[str, ...]

    @property
    def logical_document_count(self) -> int:
        return len({part.logical_document_id for part in self.parts})


def causal_key_for(trajectory_id: str, document_ordinal: int, part_index: int) -> str:
    """``{trajectoryId}:{documentOrdinal}:{partIndex}`` (plan section 10)."""
    return f"{trajectory_id}:{document_ordinal}:{part_index}"


def build_physical_plan(
    validated: ValidatedPlan,
    *,
    max_document_chars: int,
) -> PhysicalPlan:
    """Expand a validated logical plan into causally keyed physical parts."""
    last_part_causal_key: dict[int, str] = {}
    parts: list[PhysicalPart] = []
    split_records: list[dict[str, Any]] = []

    for doc in validated.documents:
        pieces = split_content(doc.spec.content, max_document_chars)
        part_count = len(pieces)
        if validated.batch_upload and part_count > 1:
            raise SplitterError(
                f"[trajectory {validated.trajectory_id}] "
                f"{doc.spec.logical_document_id}: trajectory-batch approaches "
                "require one physical part per logical document"
            )
        if part_count > 1:
            reassembled = "".join(pieces)
            if reassembled != doc.spec.content or sha256_hex(reassembled) != doc.content_hash:
                raise SplitterError(
                    f"[trajectory {validated.trajectory_id}] "
                    f"{doc.spec.logical_document_id}: reassembly verification failed"
                )
            split_records.append(
                {
                    "logical_document_id": doc.spec.logical_document_id,
                    "document_ordinal": doc.document_ordinal,
                    "part_count": part_count,
                    "part_lengths": [len(piece) for piece in pieces],
                    "original_length": len(doc.spec.content),
                    "original_content_hash": doc.content_hash,
                    "part_content_hashes": [sha256_hex(piece) for piece in pieces],
                }
            )
        predecessor_keys = tuple(
            last_part_causal_key[dep_ordinal]
            for dep_ordinal in doc.depends_on_ordinals
        )
        for part_index, piece in enumerate(pieces):
            key = causal_key_for(
                validated.trajectory_id, doc.document_ordinal, part_index
            )
            if part_index == 0:
                previous = predecessor_keys
            else:
                previous = (
                    causal_key_for(
                        validated.trajectory_id, doc.document_ordinal, part_index - 1
                    ),
                )
            parts.append(
                PhysicalPart(
                    trajectory_id=validated.trajectory_id,
                    logical_document_id=doc.spec.logical_document_id,
                    document_ordinal=doc.document_ordinal,
                    part_index=part_index,
                    part_count=part_count,
                    content=piece,
                    content_hash=sha256_hex(piece),
                    causal_key=key,
                    previous_causal_keys=previous,
                    document_type=doc.spec.document_type,
                    state_index=doc.spec.state_index,
                    step=doc.spec.step,
                    screenshot_path=doc.spec.screenshot_path,
                    approach_metadata={
                        str(k): (list(v) if isinstance(v, tuple) else v)
                        for k, v in doc.spec.metadata.items()
                    },
                    allow_parallel_upload=doc.spec.allow_parallel_upload
                    and part_count == 1,
                    depends_on_ordinals=doc.depends_on_ordinals,
                )
            )
        last_part_causal_key[doc.document_ordinal] = causal_key_for(
            validated.trajectory_id, doc.document_ordinal, part_count - 1
        )

    return PhysicalPlan(
        trajectory_id=validated.trajectory_id,
        plan_hash=validated.plan_hash,
        parts=tuple(parts),
        split_records=tuple(split_records),
        batch_upload=validated.batch_upload,
        context_from_previous_trajectory=validated.context_from_previous_trajectory,
        declared_invariants=validated.declared_invariants,
    )
