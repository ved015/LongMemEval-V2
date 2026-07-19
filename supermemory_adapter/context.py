"""Conversion of normalized evidence into official memory-context items.

The official harness consumes ``[{"type": "text"|"image", "value": ...}]``
items (memory_modules.memory.MemoryContextItem). Text items combine one
result's memory, document summaries, and chunks with stable provenance
headers; image items reference retrieved state screenshots on local disk
(plan section 17.3). Nothing is fabricated for missing fields.
"""

from __future__ import annotations

from typing import Any, Iterable

from .retrieval import EvidenceItem, ScreenshotResolver


def format_evidence_text(item: EvidenceItem) -> str:
    header_bits = [f"[Retrieved evidence {item.rank + 1}]"]
    if item.trajectory_id:
        header_bits.append(f"trajectory={item.trajectory_id}")
    if item.state_index is not None:
        header_bits.append(f"state={item.state_index}")
    if item.score is not None:
        header_bits.append(f"score={item.score:.4f}")
    lines = [" ".join(header_bits)]
    if item.memory_text:
        lines.append(f"Memory: {item.memory_text}")
    for summary in item.document_summaries:
        lines.append(f"Document summary: {summary}")
    for chunk in item.chunk_texts:
        lines.append(f"Raw content:\n{chunk}")
    return "\n".join(lines)


def build_memory_context(
    evidence: Iterable[EvidenceItem],
    *,
    include_images: bool,
    screenshot_resolver: ScreenshotResolver,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Return official context items plus image-resolution statistics."""
    items: list[dict[str, str]] = []
    seen_screenshots: set[str] = set()
    stats = {
        "screenshots_referenced": 0,
        "screenshots_attached": 0,
        "screenshots_unresolved": 0,
        "screenshots_deduplicated": 0,
    }
    for item in evidence:
        text = format_evidence_text(item)
        if text.strip():
            items.append({"type": "text", "value": text})
        if not include_images or not item.screenshot_path:
            continue
        stats["screenshots_referenced"] += 1
        resolved = screenshot_resolver(item.screenshot_path)
        if resolved is None:
            stats["screenshots_unresolved"] += 1
            continue
        if resolved in seen_screenshots:
            stats["screenshots_deduplicated"] += 1
            continue
        seen_screenshots.add(resolved)
        stats["screenshots_attached"] += 1
        items.append({"type": "image", "value": resolved})
    return items, stats
