# Approach 1 (the independent-batch approach validated on Small Enterprise):
# - Convert each trajectory into one overview, one document per observed state,
#   and one final result document. The goal appears only in the overview and the
#   runner outcome only in the result.
# - Turn every raw accessibility tree into deterministic structured evidence.
#   Agent thoughts and attempted actions remain explicitly marked as unverified;
#   observed controls, complete option/checkbox/radio collections, visible table
#   rows, labels, alerts, and residual labelled evidence are retained separately.
# - Submit all documents belonging to one trajectory in a single V3 batch. The
#   documents have no state-to-state dependencies or ingestion metadata filters,
#   and trajectories never receive context from other trajectories. Consequently,
#   independent trajectory batches can be processed concurrently.
# - Shared ingestion infrastructure supplies dreaming="instant", deterministic
#   IDs, checkpoint/resume, retries, and status polling; those are not duplicated
#   in this conversion file.
# - The validated reference run used 100 independent trajectories with concurrency
#   20 in container lme_small_approach1_full_haystack (the approach's former name),
#   then searched the entire container with unfiltered V4 hybrid retrieval at
#   limit=10. Qwen3.5-9B answered and GPT-5.2 evaluated 211 Enterprise questions.
#   Retrieval/evaluation settings remain runtime configuration, not approach logic.

"""Independent trajectory-batched structured documents for LongMemEval-V2."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Any, Mapping

from . import register_approach
from .base import ApproachContext, DocumentPlan, DocumentSpec, TrajectoryConversionApproach


EVIDENCE_FORMAT = "structured-accessibility-v1"

_NODE_ID_PREFIX = re.compile(r"^\s*\[[^\]]+\]\s*")
_PRIVATE_USE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]")
_ESCAPED_PRIVATE_USE = re.compile(r"\\u(?:[eEfF][0-9a-fA-F]{3})")
_STRUCTURAL_ROLES = {
    "generic",
    "group",
    "main",
    "row",
    "rowgroup",
    "list",
    "listbox",
    "menu",
    "toolbar",
}
_TABLE_ROLES = {"table", "grid", "treegrid"}
_TABLE_CELL_ROLES = {"gridcell", "cell", "rowheader"}
_LANDMARK_ROLES = {
    "dialog",
    "form",
    "navigation",
    "region",
    "tabpanel",
    "tablist",
}
_ALERT_ROLES = {"alert", "status", "log", "marquee", "timer"}
_CONTROL_ROLES = {
    "button",
    "link",
    "menuitem",
    "tab",
    "textbox",
    "searchbox",
    "combobox",
    "switch",
    "slider",
    "spinbutton",
}
_STATE_ATTRIBUTE_NAMES = (
    "value",
    "placeholder",
    "checked",
    "selected",
    "expanded",
    "disabled",
    "required",
    "pressed",
    "level",
    "live",
    "hasPopup",
    "autocomplete",
)


@dataclass(frozen=True)
class _Node:
    role: str
    label: str
    attributes: tuple[str, ...]
    indent: int


@dataclass
class _TableGroup:
    title: str
    headers: tuple[str, ...]
    rows: list[tuple[str, ...]]


@dataclass(frozen=True)
class _StructuredEvidence:
    page_titles: tuple[str, ...]
    landmarks: tuple[_Node, ...]
    alerts: tuple[_Node, ...]
    headings: tuple[_Node, ...]
    options: tuple[_Node, ...]
    checkboxes: tuple[_Node, ...]
    radios: tuple[_Node, ...]
    controls: tuple[_Node, ...]
    other: tuple[_Node, ...]
    tables: tuple[_TableGroup, ...]
    unparsed_lines: tuple[str, ...]


def _clean_text(value: Any) -> str:
    text = html.unescape(str(value or ""))
    text = _PRIVATE_USE.sub("", text)
    text = _ESCAPED_PRIVATE_USE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalization_key(value: str) -> str:
    return " ".join(
        "".join(character.casefold() if character.isalnum() else " " for character in value).split()
    )


def _ordered_unique_strings(values: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        key = _normalization_key(value)
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(value)
    return tuple(output)


def _ordered_unique_nodes(nodes: list[_Node]) -> tuple[_Node, ...]:
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    output: list[_Node] = []
    for node in nodes:
        key = (node.role.casefold(), _normalization_key(node.label), node.attributes)
        if key in seen:
            continue
        seen.add(key)
        output.append(node)
    return tuple(output)


def _quoted_value(text: str, quote_index: int) -> tuple[str, int] | None:
    """Read one single-quoted value, allowing apostrophes inside a label."""
    for index in range(quote_index + 1, len(text)):
        if text[index] != "'":
            continue
        suffix = text[index + 1 :]
        if not suffix or suffix.startswith(","):
            return text[quote_index + 1 : index], index
    return None


def _attribute_value(line: str, name: str) -> str | None:
    match = re.search(rf"\b{re.escape(name)}=", line)
    if match is None:
        return None
    start = match.end()
    if start >= len(line):
        return ""
    if line[start] == "'":
        quoted = _quoted_value(line, start)
        return quoted[0] if quoted is not None else line[start + 1 :]
    end = start
    while end < len(line) and line[end] not in {",", " ", "\t"}:
        end += 1
    return line[start:end]


def _parse_node(raw_line: str) -> _Node | None:
    prefix = re.match(r"^[\t ]*", raw_line)
    indent = len((prefix.group(0) if prefix else "").expandtabs(2))
    line = _NODE_ID_PREFIX.sub("", raw_line).strip()
    if not line:
        return None
    role_match = re.match(r"([A-Za-z][A-Za-z0-9_-]*)\b", line)
    if role_match is None:
        return None
    role = role_match.group(1)
    quote_index = line.find("'", role_match.end())
    if quote_index < 0:
        return None
    quoted = _quoted_value(line, quote_index)
    if quoted is None:
        return None
    raw_label, _ = quoted
    attributes: list[str] = []
    for name in _STATE_ATTRIBUTE_NAMES:
        value = _attribute_value(line, name)
        if value is None:
            continue
        cleaned = _clean_text(value)
        if cleaned or value == "":
            attributes.append(f"{name}={cleaned or '(empty)'}")
    return _Node(
        role=role,
        label=_clean_text(raw_label),
        attributes=tuple(attributes),
        indent=indent,
    )


def _clean_header(label: str) -> str:
    cleaned = re.sub(r"\s+column options$", "", _clean_text(label), flags=re.IGNORECASE)
    words = cleaned.split()
    for split_at in range(1, len(words)):
        left = " ".join(words[:split_at])
        right = " ".join(words[split_at:])
        if _normalization_key(left) == _normalization_key(right):
            return left
    return cleaned or "(unnamed column)"


def _table_cell(label: str) -> str:
    cleaned = _clean_text(label)
    return cleaned if cleaned else "(empty)"


def _parse_accessibility_tree(tree: str) -> _StructuredEvidence:
    general_nodes: list[_Node] = []
    unparsed_lines: list[str] = []
    tables: list[_TableGroup] = []
    active_row_indent: int | None = None
    active_headers: list[str] = []
    active_cells: list[str] = []
    current_headers: tuple[str, ...] = ()
    current_table_title = "Visible table"

    def flush_row() -> None:
        nonlocal active_row_indent, active_headers, active_cells, current_headers
        if active_headers:
            current_headers = tuple(_clean_header(value) for value in active_headers)
        if active_cells:
            row = tuple(_table_cell(value) for value in active_cells)
            if not tables or tables[-1].headers != current_headers or tables[-1].title != current_table_title:
                tables.append(_TableGroup(current_table_title, current_headers, []))
            tables[-1].rows.append(row)
        active_row_indent = None
        active_headers = []
        active_cells = []

    for raw_line in tree.splitlines():
        node = _parse_node(raw_line)
        if node is None:
            stripped = _clean_text(_NODE_ID_PREFIX.sub("", raw_line))
            if stripped and ("'" in raw_line or "value=" in raw_line):
                unparsed_lines.append(stripped)
            continue

        if active_row_indent is not None and node.indent <= active_row_indent:
            flush_row()

        role_key = node.role.casefold()
        if role_key == "row":
            flush_row()
            active_row_indent = node.indent
            continue

        if active_row_indent is not None and node.indent > active_row_indent:
            if role_key == "columnheader":
                active_headers.append(node.label)
            elif role_key in _TABLE_CELL_ROLES:
                active_cells.append(node.label)
            # Descendants such as a button inside a table cell are represented
            # by the cell itself and are intentionally not duplicated below.
            continue

        if role_key in _TABLE_ROLES:
            flush_row()
            current_headers = ()
            current_table_title = node.label or "Visible table"
            continue
        if role_key == "rowgroup":
            continue
        general_nodes.append(node)
    flush_row()

    page_titles = _ordered_unique_strings(
        [node.label for node in general_nodes if node.role.casefold() == "rootwebarea" and node.label]
    )
    landmarks: list[_Node] = []
    alerts: list[_Node] = []
    headings: list[_Node] = []
    options: list[_Node] = []
    checkboxes: list[_Node] = []
    radios: list[_Node] = []
    controls: list[_Node] = []
    other_non_static: list[_Node] = []
    static_nodes: list[_Node] = []

    for node in general_nodes:
        role = node.role.casefold()
        if role == "rootwebarea":
            continue
        if role in _LANDMARK_ROLES:
            if node.label or node.attributes:
                landmarks.append(node)
        elif role in _ALERT_ROLES or any(value.startswith("live=") for value in node.attributes):
            if node.label or node.attributes:
                alerts.append(node)
        elif role == "heading":
            headings.append(node)
        elif role == "option":
            options.append(node)
        elif role == "checkbox":
            checkboxes.append(node)
        elif role == "radio":
            radios.append(node)
        elif role in _CONTROL_ROLES:
            controls.append(node)
        elif role.casefold() == "statictext":
            if node.label:
                static_nodes.append(node)
        elif role not in _STRUCTURAL_ROLES and (node.label or node.attributes):
            other_non_static.append(node)

    represented_labels = {
        _normalization_key(node.label)
        for node in landmarks + alerts + headings + options + checkboxes + radios + controls + other_non_static
        if node.label
    }
    other = list(other_non_static)
    for node in static_nodes:
        key = _normalization_key(node.label)
        if key and key not in represented_labels:
            represented_labels.add(key)
            other.append(node)

    return _StructuredEvidence(
        page_titles=page_titles,
        landmarks=_ordered_unique_nodes(landmarks),
        alerts=_ordered_unique_nodes(alerts),
        headings=_ordered_unique_nodes(headings),
        # Collection roles intentionally preserve order and repeated labels.
        options=tuple(options),
        checkboxes=tuple(checkboxes),
        radios=tuple(radios),
        controls=_ordered_unique_nodes(controls),
        other=_ordered_unique_nodes(other),
        tables=tuple(tables),
        unparsed_lines=_ordered_unique_strings(unparsed_lines),
    )


def _format_node(node: _Node) -> str:
    label = node.label or "(unnamed)"
    suffix = f" [{', '.join(node.attributes)}]" if node.attributes else ""
    return f"- {node.role}: {label}{suffix}"


def _append_nodes(lines: list[str], heading: str, nodes: tuple[_Node, ...]) -> None:
    if not nodes:
        return
    lines.extend(["", heading, *(_format_node(node) for node in nodes)])


def _append_complete_collection(
    lines: list[str], heading: str, collection_name: str, nodes: tuple[_Node, ...]
) -> None:
    if not nodes:
        return
    lines.extend(
        [
            "",
            heading,
            f"Observed {collection_name} count: {len(nodes)}",
            f"Completeness scope: all {collection_name} roles in this captured snapshot.",
            *(_format_node(node) for node in nodes),
        ]
    )


def _append_tables(lines: list[str], tables: tuple[_TableGroup, ...]) -> None:
    for table_number, table in enumerate(tables, start=1):
        lines.extend(["", f"## TABLE {table_number}: {table.title}"])
        if table.headers:
            lines.append(f"Visible columns ({len(table.headers)}) in order: {' | '.join(table.headers)}")
        else:
            lines.append("Visible column labels were unavailable for this table.")
        lines.append(f"Visible row count: {len(table.rows)}")
        lines.append("Completeness scope: visible rows in this captured snapshot, not the full paginated dataset.")
        for row_number, row in enumerate(table.rows, start=1):
            lines.append(f"### Record {row_number}")
            if table.headers and len(table.headers) == len(row):
                lines.extend(
                    f"- {header}: {value}" for header, value in zip(table.headers, row, strict=True)
                )
            else:
                lines.append(
                    f"Schema mismatch: {len(table.headers)} visible headers and {len(row)} visible cells; values are preserved without inferred bindings."
                )
                lines.extend(f"- Ordered cell {index}: {value}" for index, value in enumerate(row, start=1))


def _overview_document(simplified: Mapping[str, Any], context: ApproachContext) -> DocumentSpec:
    content = "\n".join(
        [
            "# STATE_-1: TRAJECTORY OVERVIEW",
            f"Trajectory ID: {context.trajectory_id}",
            f"Domain: {context.domain}",
            f"Start URL: {simplified['start_url']}",
            "Document role: requested goal only; this is not proof that the task succeeded.",
            "",
            "## Requested goal",
            str(simplified["goal"]),
        ]
    )
    return DocumentSpec(
        logical_document_id="overview",
        content=content,
        metadata={
            "evidenceFormat": EVIDENCE_FORMAT,
            "sequenceIndex": -1,
            "contentRole": "trajectory_goal",
        },
        document_type="overview",
    )


def _state_document(
    state: Mapping[str, Any],
    *,
    context: ApproachContext,
    previous_id: str,
) -> DocumentSpec:
    state_index = int(state["state_index"])
    step = int(state["step"])
    evidence = _parse_accessibility_tree(str(state.get("text") or ""))
    lines = [
        f"# STATE_{state_index}: STRUCTURED UI OBSERVATION",
        f"Trajectory ID: {context.trajectory_id}",
        f"State index: {state_index}",
        f"Step: {step}",
        f"URL: {state['url']}",
        "Document role: UI observed at this state, followed by an unverified interpretation and attempted action.",
        "",
        "## Agent interpretation or next-step plan (unverified)",
        str(state.get("thoughts") or "No agent interpretation was recorded."),
        "",
        "## Action issued after this observation (attempted, not proof of success)",
        str(state.get("action") or "No action was issued from this state."),
        "",
        "## Observed accessibility evidence",
        f"Page titles: {' | '.join(evidence.page_titles) if evidence.page_titles else 'unknown'}",
    ]
    _append_nodes(lines, "## Page landmarks and dialogs", evidence.landmarks)
    _append_nodes(lines, "## Alerts and status messages", evidence.alerts)
    _append_nodes(lines, "## Headings", evidence.headings)
    _append_complete_collection(lines, "## COMPLETE COLLECTION: options", "option", evidence.options)
    _append_complete_collection(
        lines, "## COMPLETE COLLECTION: checkboxes", "checkbox", evidence.checkboxes
    )
    _append_complete_collection(lines, "## COMPLETE COLLECTION: radio choices", "radio", evidence.radios)
    _append_nodes(lines, "## Interactive controls", evidence.controls)
    _append_tables(lines, evidence.tables)
    _append_nodes(lines, "## Other exact visible evidence", evidence.other)
    if evidence.unparsed_lines:
        lines.extend(
            [
                "",
                "## Residual labelled accessibility evidence",
                "These source lines were preserved because they contained labelled or valued evidence that was not structurally classified.",
                *(f"- {line}" for line in evidence.unparsed_lines),
            ]
        )
    if not any(
        (
            evidence.page_titles,
            evidence.landmarks,
            evidence.alerts,
            evidence.headings,
            evidence.options,
            evidence.checkboxes,
            evidence.radios,
            evidence.controls,
            evidence.tables,
            evidence.other,
            evidence.unparsed_lines,
        )
    ):
        lines.append("No named accessibility evidence was captured in this snapshot.")

    screenshot_path = (
        context.screenshot_paths[state_index]
        if state_index < len(context.screenshot_paths)
        else None
    )
    return DocumentSpec(
        logical_document_id=f"state-{state_index:04d}",
        content="\n".join(lines),
        metadata={
            "evidenceFormat": EVIDENCE_FORMAT,
            "sequenceIndex": state_index,
            "contentRole": "ui_state_transition",
        },
        source_state_indices=(state_index,),
        depends_on=(previous_id,),
        document_type="state",
        state_index=state_index,
        step=step,
        screenshot_path=screenshot_path,
    )


def _result_document(
    simplified: Mapping[str, Any],
    *,
    context: ApproachContext,
    previous_id: str,
) -> DocumentSpec:
    states = simplified["states"]
    final_state_index = max(int(state["state_index"]) for state in states)
    outcome = simplified.get("outcome")
    content = "\n".join(
        [
            "# RESULT: TRAJECTORY OUTCOME",
            f"Trajectory ID: {context.trajectory_id}",
            "Document role: final runner outcome only; it does not restate the goal or override observed UI facts.",
            f"Final outcome: {outcome if outcome is not None else 'unknown'}",
        ]
    )
    return DocumentSpec(
        logical_document_id="result",
        content=content,
        metadata={
            "evidenceFormat": EVIDENCE_FORMAT,
            "sequenceIndex": final_state_index + 1,
            "contentRole": "trajectory_outcome",
        },
        depends_on=(previous_id,),
        document_type="result",
    )


def _independent(document: DocumentSpec) -> DocumentSpec:
    """Make one document independent without changing its content or metadata."""
    return replace(document, depends_on=(), allow_parallel_upload=True)


@register_approach
class Approach1(TrajectoryConversionApproach):
    """One independent V3 document batch per trajectory."""

    name = "Approach_1"
    version = 1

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

        # The helper signatures accept predecessor IDs so the content-building
        # functions stay reusable. This approach deliberately clears those
        # dependencies before returning its plan.
        documents: list[DocumentSpec] = [
            _independent(_overview_document(simplified, context))
        ]
        for state in states:
            documents.append(
                _independent(
                    _state_document(
                        state,
                        context=context,
                        previous_id="unused-in-independent-batch",
                    )
                )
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
            context_from_previous_trajectory=False,
            declared_invariants=self.declared_invariants(),
            notes=(
                "Independent V3 batch per trajectory with structured accessibility "
                "documents and no state-level or cross-trajectory ingestion context."
            ),
        )

    def declared_invariants(self) -> tuple[str, ...]:
        return (
            "the goal appears only in the overview document",
            "the final outcome appears only in the result document",
            "one logical document is produced per observed state",
            "agent thoughts, attempted actions, and observed UI evidence are explicitly separated",
            "complete option, checkbox, and radio collections preserve displayed order and count",
            "table values are bound to headers only when their cardinalities match",
            "documents inside one trajectory have no causal dependencies",
            "all documents for one trajectory are submitted in one V3 batch",
            "no trajectory receives ingestion context from any other trajectory",
            "independent trajectories may be processed concurrently",
            "no cross-state persistent-shell deduplication is performed",
            "the benchmark question and gold answer are never used",
        )
