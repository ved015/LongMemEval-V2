"""Supermemory backend adapter for the official LongMemEval-V2 harness.

This package owns only the Supermemory-specific responsibilities described in
the integration plan:

1. converting one official trajectory into deterministic Supermemory documents
   (through pluggable approaches; see ``supermemory_adapter.approaches``);
2. ingesting those documents safely and sequentially per declared dependencies;
3. waiting for indexing and memory extraction;
4. checkpointing every remote side effect (SQLite, WAL);
5. resuming without duplicate documents (deterministic ``customId`` upserts);
6. querying Supermemory using V4 hybrid search;
7. converting search results into the official text/image memory-context
   format;
8. saving enough provenance to audit and reproduce every score.

The official reader, evaluators, dataset splitting, aggregation, and
leaderboard logic remain untouched upstream code.
"""

from __future__ import annotations

# Version of the adapter's persisted formats (checkpoint schema, manifests,
# metadata layout, customId derivation). Bump when any of those change in a
# backward-incompatible way; resumes across versions are rejected.
ADAPTER_SCHEMA_VERSION = 1

# Version of the DocumentPlan validation contract.
DOCUMENT_PLAN_VERSION = 1

# Version of the lossless splitter algorithm.
SPLITTER_VERSION = 1

# Version of the search-result normalization algorithm (part of the query
# fingerprint so cached evidence is invalidated when normalization changes).
RETRIEVAL_NORMALIZATION_VERSION = 1

# Upstream commit this fork was created from (recorded per plan section 4.2).
UPSTREAM_PINNED_COMMIT = "be15ea6e995462f3391c1a610892df3f67dfa7bd"

__all__ = [
    "ADAPTER_SCHEMA_VERSION",
    "DOCUMENT_PLAN_VERSION",
    "SPLITTER_VERSION",
    "RETRIEVAL_NORMALIZATION_VERSION",
    "UPSTREAM_PINNED_COMMIT",
]
