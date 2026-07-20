# Approach 2: trajectory-chained batches without accessibility-tree evidence.
# - Keep Approach 1's overview -> one document per state -> result layout.
#   The requested goal appears only in the overview and the runner outcome only
#   in the result.
# - State documents retain trajectory/state identifiers, step, URL, the agent's
#   interpretation or plan, and the issued action. The raw accessibility tree,
#   every parsed accessibility section, and all tree-derived evidence are omitted.
# - Documents inside one trajectory have no dependencies and are submitted in a
#   single V3 batch with dreaming="instant".
# - Trajectories are processed strictly in official haystack order. Every document
#   in trajectory N uses filterByMetadata scoped by this run's runFingerprint and
#   trajectory N-1's trajectoryId, so only memories sourced from the immediately
#   previous trajectory can inform extraction. The first trajectory uses the
#   adapter's empty self-scope and therefore receives no earlier memory context.
# - The intended container tag is sm_project_lme_small_approach2_full. Set its
#   entityContext before ingestion; entity context guides extraction and is
#   distinct from the previous-trajectory metadata filter.

"""Sequential trajectory-context batches with accessibility trees omitted."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

from . import register_approach
from .Approach_1 import _overview_document, _result_document
from .base import (
    ApproachContext,
    DocumentPlan,
    DocumentSpec,
    TrajectoryConversionApproach,
)


STATE_FORMAT = "agent-transition-no-accessibility-v1"


def _state_document_without_accessibility(
    state: Mapping[str, Any],
    *,
    context: ApproachContext,
) -> DocumentSpec:
    """Preserve the agent transition while excluding all accessibility evidence."""
    state_index = int(state["state_index"])
    step = int(state["step"])
    content = "\n".join(
        [
            f"# STATE_{state_index}: AGENT TRANSITION",
            f"Trajectory ID: {context.trajectory_id}",
            f"State index: {state_index}",
            f"Step: {step}",
            f"URL: {state['url']}",
            "Document role: agent interpretation and attempted action only; "
            "this is not proof that the UI changed or the task succeeded.",
            "",
            "## Agent interpretation or next-step plan (unverified)",
            str(state.get("thoughts") or "No agent interpretation was recorded."),
            "",
            "## Action issued from this state (attempted, not proof of success)",
            str(state.get("action") or "No action was issued from this state."),
            "",
            "## Evidence boundary",
            "The accessibility tree and all tree-derived UI evidence are intentionally excluded.",
        ]
    )
    screenshot_path = (
        context.screenshot_paths[state_index]
        if state_index < len(context.screenshot_paths)
        else None
    )
    return DocumentSpec(
        logical_document_id=f"state-{state_index:04d}",
        content=content,
        metadata={
            "evidenceFormat": STATE_FORMAT,
            "sequenceIndex": state_index,
            "contentRole": "agent_state_transition",
        },
        source_state_indices=(state_index,),
        document_type="state",
        state_index=state_index,
        step=step,
        screenshot_path=screenshot_path,
        allow_parallel_upload=True,
    )


def _independent(document: DocumentSpec) -> DocumentSpec:
    """Clear intra-trajectory dependencies without changing document content."""
    metadata = dict(document.metadata)
    metadata["evidenceFormat"] = STATE_FORMAT
    return replace(
        document,
        metadata=metadata,
        depends_on=(),
        allow_parallel_upload=True,
    )


@register_approach
class Approach2(TrajectoryConversionApproach):
    """One ordered, previous-trajectory-scoped V3 batch per trajectory."""

    name = "Approach_2"
    version = 1
    source_dependency_modules = (
        "supermemory_adapter.approaches.Approach_1",
    )

    def plan(
        self,
        trajectory: Mapping[str, Any],
        context: ApproachContext,
    ) -> DocumentPlan:
        del trajectory  # The normalized trajectory is the deterministic source of truth.
        simplified = context.simplified_trajectory
        states = sorted(
            simplified["states"], key=lambda state: int(state["state_index"])
        )
        documents: list[DocumentSpec] = [
            _independent(_overview_document(simplified, context))
        ]
        documents.extend(
            _state_document_without_accessibility(state, context=context)
            for state in states
        )
        documents.append(
            _independent(
                _result_document(
                    simplified,
                    context=context,
                    previous_id="unused-in-independent-batch",
                )
            )
        )

        return DocumentPlan(
            trajectory_id=context.trajectory_id,
            documents=tuple(documents),
            batch_upload=True,
            context_from_previous_trajectory=True,
            declared_invariants=self.declared_invariants(),
            notes=(
                "Sequential V3 trajectory batches with no accessibility-tree content; "
                "each non-root trajectory extracts against only the immediately "
                "preceding trajectory's memories."
            ),
        )

    def declared_invariants(self) -> tuple[str, ...]:
        return (
            "the goal appears only in the overview document",
            "the final outcome appears only in the result document",
            "one logical document is produced per observed state",
            "state documents contain no raw or parsed accessibility-tree evidence",
            "agent thoughts and attempted actions are explicitly marked as unverified",
            "documents inside one trajectory have no causal dependencies",
            "all documents for one trajectory are submitted in one V3 batch",
            "each non-root trajectory receives context only from the immediately previous trajectory",
            "previous-trajectory filters include both runFingerprint and trajectoryId",
            "trajectories are processed sequentially in official haystack order",
            "the first trajectory receives no pre-existing memory context",
            "the benchmark question and gold answer are never used",
        )
