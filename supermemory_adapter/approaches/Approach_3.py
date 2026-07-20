# Approach 3: Approach 1 documents plus container-level entity context.
# - Document conversion is byte-for-byte identical to Approach 1: one overview,
#   one structured accessibility document per observed state, and one result.
# - The goal appears only in the overview, the runner outcome only in the result,
#   and agent thoughts/actions remain separate from observed accessibility evidence.
# - Documents inside a trajectory are uploaded together in one V3 batch.
# - There is no previous-trajectory ingestion context: trajectory N never uses
#   memories from trajectory N-1. The adapter's self-scoped empty filter remains
#   enabled so no existing state or trajectory memories can leak into extraction.
# - Independent trajectories may therefore run concurrently. The corresponding
#   ingestion config uses trajectory_concurrency=10 and max_in_flight_requests=10.
# - The intended container is sm_project_lme_small_approach3_full. Its entityContext
#   must be set before ingestion; entity context guides extraction but does not
#   expose memories from another trajectory.

"""Approach 1 conversion with an entity-context-controlled container."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

from . import register_approach
from .Approach_1 import Approach1
from .base import ApproachContext, DocumentPlan, TrajectoryConversionApproach


@register_approach
class Approach3(TrajectoryConversionApproach):
    """Exact Approach 1 documents with independent trajectory scheduling."""

    name = "Approach_3"
    version = 1
    source_dependency_modules = (
        "supermemory_adapter.approaches.Approach_1",
    )

    def plan(
        self,
        trajectory: Mapping[str, Any],
        context: ApproachContext,
    ) -> DocumentPlan:
        approach1_plan = Approach1().plan(trajectory, context)
        return replace(
            approach1_plan,
            context_from_previous_trajectory=False,
            declared_invariants=self.declared_invariants(),
            notes=(
                "Approach 1 document bytes and independent V3 trajectory batches; "
                "container-level entity context is configured externally."
            ),
        )

    def declared_invariants(self) -> tuple[str, ...]:
        return (
            "document content and structured accessibility parsing are identical to Approach 1",
            *Approach1().declared_invariants(),
            "entity context is container configuration and does not alter document bytes",
        )
