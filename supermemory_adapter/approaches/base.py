"""Conversion contract between one official trajectory and its document plan.

An approach decides how one raw LongMemEval-V2 trajectory becomes one or more
logical documents (plan section 9). It is pure and declarative: it may not
make network requests, know API keys or container tags, poll status, retry,
checkpoint, or search. Those behaviors live in shared infrastructure so every
approach is benchmarked under identical operational conditions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

# Metadata keys owned by shared infrastructure (plan section 8.3). Approaches
# may not emit them directly; typed DocumentSpec fields feed the ones whose
# values are approach-specific (stateIndex, step, screenshotPath).
RESERVED_METADATA_KEYS = frozenset(
    {
        "benchmark",
        "adapterSchemaVersion",
        "runFingerprint",
        "tier",
        "domain",
        "haystackHash",
        "trajectoryId",
        "trajectoryOrder",
        "previousTrajectoryId",
        "documentType",
        "stateIndex",
        "step",
        "documentOrdinal",
        "partIndex",
        "partCount",
        "contentHash",
        "causalKey",
        "previousCausalKey",
        "screenshotPath",
        "logicalDocumentId",
    }
)

MetadataValue = str | int | float | bool | tuple[str, ...] | list[str]


@dataclass(frozen=True)
class DocumentSpec:
    """One logical document an approach wants uploaded.

    Only non-secret declarative fields. ``depends_on`` names other logical
    document IDs from the same plan; the ingestion engine serializes a
    document after its dependencies and scopes its memory extraction to them.
    """

    logical_document_id: str
    content: str
    metadata: Mapping[str, MetadataValue] = field(default_factory=dict)
    source_state_indices: tuple[int, ...] = ()
    local_attachment_paths: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    allow_parallel_upload: bool = False
    document_type: str = "document"
    state_index: int | None = None
    step: int | None = None
    screenshot_path: str | None = None
    allow_duplicate_content: bool = False

    def canonical_payload(self) -> dict[str, Any]:
        """Deterministic serialization used for plan-equality checks."""
        return {
            "logical_document_id": self.logical_document_id,
            "content": self.content,
            "metadata": {str(k): _canonical_value(v) for k, v in sorted(self.metadata.items())},
            "source_state_indices": list(self.source_state_indices),
            "local_attachment_paths": list(self.local_attachment_paths),
            "depends_on": list(self.depends_on),
            "allow_parallel_upload": self.allow_parallel_upload,
            "document_type": self.document_type,
            "state_index": self.state_index,
            "step": self.step,
            "screenshot_path": self.screenshot_path,
            "allow_duplicate_content": self.allow_duplicate_content,
        }


def _canonical_value(value: MetadataValue) -> Any:
    if isinstance(value, tuple):
        return list(value)
    return value


@dataclass(frozen=True)
class DocumentPlan:
    """Ordered logical documents produced from one trajectory."""

    trajectory_id: str
    documents: tuple[DocumentSpec, ...]
    # Upload every physical document for this trajectory through one
    # POST /v3/documents/batch request. Documents must have no intra-trajectory
    # dependencies and must fit without splitting.
    batch_upload: bool = False
    # Scope every document's ingestion-time context to memories whose source
    # metadata belongs to the immediately previous trajectory in haystack
    # order. This also forces trajectories to be processed sequentially.
    context_from_previous_trajectory: bool = False
    declared_invariants: tuple[str, ...] = ()
    notes: str | None = None

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "documents": [doc.canonical_payload() for doc in self.documents],
            "batch_upload": self.batch_upload,
            "context_from_previous_trajectory": self.context_from_previous_trajectory,
            "declared_invariants": list(self.declared_invariants),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ApproachContext:
    """Read-only inputs an approach may use besides the raw trajectory."""

    trajectory_id: str
    trajectory_order: int
    tier: str
    domain: str
    simplified_trajectory: Mapping[str, Any]
    screenshot_paths: tuple[str, ...]
    data_root: str | None = None

    @staticmethod
    def freeze(payload: dict[str, Any]) -> Mapping[str, Any]:
        return MappingProxyType(payload)


class TrajectoryConversionApproach(ABC):
    """Base class for user-supplied conversion strategies.

    Subclasses set ``name`` (unique registry key) and ``version`` (bump on any
    behavior change; part of the run fingerprint together with the module
    source hash) and implement :meth:`plan`.
    """

    name: str = ""
    version: int = 0
    # Modules whose source directly defines this approach's behavior. Their
    # bytes are included in the approach source hash for reproducible resumes.
    source_dependency_modules: tuple[str, ...] = ()

    @abstractmethod
    def plan(
        self,
        trajectory: Mapping[str, Any],
        context: ApproachContext,
    ) -> DocumentPlan:
        """Convert one raw official trajectory into a deterministic plan.

        Must be a pure function of its inputs: same trajectory + context must
        produce a byte-identical plan (the validator enforces this by calling
        it twice).
        """
        raise NotImplementedError

    def declared_invariants(self) -> tuple[str, ...]:
        """Human-readable invariants this approach guarantees.

        Displayed in the dry-run report (plan section 9.3). Override to
        declare approach-specific retention/leakage properties.
        """
        return ()
