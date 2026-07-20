"""Validated adapter configuration and run/container/query identity.

One validated configuration object controls every ingestion and search
behavior (plan section 7). No behavior hides behind ad-hoc environment
defaults: environment variables supply only secrets (by name) and the base
URL. Every parameter that can change benchmark behavior is part of the run
fingerprint, so nothing changes silently between resume attempts.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

from . import (
    ADAPTER_SCHEMA_VERSION,
    DOCUMENT_PLAN_VERSION,
    RETRIEVAL_NORMALIZATION_VERSION,
    SPLITTER_VERSION,
    UPSTREAM_PINNED_COMMIT,
)
from .errors import ConfigurationError, MissingSecretError
from .manifests import canonical_json, sha256_hex, stable_hash

# containerTag / customId charset accepted by the Supermemory API
# (validated identifier: <=100 chars of [a-zA-Z0-9_:-]).
VALID_IDENTIFIER_PATTERN = re.compile(r"^[a-zA-Z0-9_:-]+$")
MAX_IDENTIFIER_LENGTH = 100

_UNSET = object()


def load_dotenv_local(repo_root: Path | None = None) -> None:
    """Load KEY=VALUE lines from .env.local without overriding existing env.

    Only used by operator entry points; library code never reads files for
    secrets implicitly beyond this explicit opt-in call.
    """
    root = repo_root or Path(__file__).resolve().parents[1]
    env_path = root / ".env.local"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class SupermemoryAdapterConfig:
    """Declarative adapter configuration (no secrets, no absolute paths)."""

    # Identity / approach
    adapter_schema_version: int = ADAPTER_SCHEMA_VERSION
    approach: str = ""
    approach_version: int | None = None  # optional pin; checked if set
    container_prefix: str = "lme-v2"
    # Optional exact operator-selected namespace. When omitted, the adapter
    # derives a deterministic tag from the prefix, tier, domain, haystack, and
    # config hashes. The override participates in the run fingerprint so a
    # fresh named container cannot reuse customIds from another namespace.
    container_tag_override: str | None = None
    dataset_revision: str = "unspecified"

    # Concurrency (plan section 11.1). The defaults are placeholders; freeze
    # tuned values through live canaries before a reported run.
    trajectory_concurrency: int = 4
    document_concurrency_per_trajectory: int = 1
    max_in_flight_requests: int = 16

    # Search (plan section 17)
    search_mode: str = "hybrid"
    search_limit: int = 100
    search_threshold: float = 0.3
    rerank: bool = False
    rewrite_query: bool = False
    include_summaries: bool = True
    # Retain chunk evidence returned by normal searchMode="hybrid". This is an
    # adapter normalization switch, not the deprecated V4 include.chunks flag.
    include_chunks: bool = True
    include_documents: bool = True
    include_related_memories: bool = False
    include_retrieved_state_images: bool = True
    search_timeout_seconds: float = 180.0
    max_search_attempts: int = 5

    # Ingestion
    max_upload_attempts: int = 8
    indexing_timeout_seconds: float = 1800.0
    poll_interval_seconds: float = 2.0
    poll_interval_max_seconds: float = 15.0
    stabilization_seconds: float = 0.0
    max_document_chars: int = 200_000
    # Benchmark ingestion is locked to "instant": it processes each document
    # independently and makes the causal filter deterministic. The API's
    # dynamic mode has a separate dreamingStatus lifecycle and timing-dependent
    # grouping, so it is intentionally rejected for scored runs.
    dreaming: str = "instant"
    # Memory-extraction context filter for root documents (no declared
    # predecessor). "self" scopes the ingestion-time metadata filter to the
    # document's own causalKey, which matches nothing at extraction time and
    # guarantees no cross-trajectory context. "none" sends no filter, letting
    # the service pull any container memories as context.
    root_filter_mode: str = "self"
    # Multi-predecessor plans are rejected until the preflight confirms that
    # array-valued filterByMetadata expresses OR semantics on this account.
    allow_multi_predecessor: bool = False
    record_memory_counts: bool = True

    # HTTP behavior
    request_timeout_seconds: float = 120.0
    connect_timeout_seconds: float = 15.0
    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 60.0

    # Checkpointing
    checkpoint_backend: str = "sqlite"
    resume: bool = True
    force_new_run: bool = False
    # When true, the current fork commit participates in the run fingerprint,
    # so ANY commit invalidates existing containers (maximum strictness for
    # frozen, reported runs). When false, behavior-relevant code is still
    # pinned through the adapter/plan/splitter/normalization versions and the
    # approach source hash, and the actual commit is recorded in the run
    # manifest for provenance.
    fingerprint_includes_repo_commit: bool = False

    # Secrets are referenced by environment-variable *name* only.
    api_key_env: str = "SUPERMEMORY_API_KEY"
    base_url_env: str = "SUPERMEMORY_BASE_URL"
    default_base_url: str = "https://api.supermemory.ai"

    def __post_init__(self) -> None:
        require = _require_config
        require(
            self.adapter_schema_version == ADAPTER_SCHEMA_VERSION,
            f"adapter_schema_version must be {ADAPTER_SCHEMA_VERSION}, "
            f"got {self.adapter_schema_version}",
        )
        require(
            isinstance(self.approach, str) and self.approach.strip() != "",
            "approach must be a non-empty string naming a registered "
            "trajectory-to-document conversion approach",
        )
        require(
            bool(VALID_IDENTIFIER_PATTERN.match(self.container_prefix)),
            "container_prefix must match [a-zA-Z0-9_:-]+",
        )
        if self.container_tag_override is not None:
            require(
                isinstance(self.container_tag_override, str)
                and bool(VALID_IDENTIFIER_PATTERN.match(self.container_tag_override)),
                "container_tag_override must match [a-zA-Z0-9_:-]+",
            )
            require(
                len(self.container_tag_override) <= MAX_IDENTIFIER_LENGTH,
                f"container_tag_override must be <= {MAX_IDENTIFIER_LENGTH} characters",
            )
        require(self.trajectory_concurrency >= 1, "trajectory_concurrency must be >= 1")
        require(
            self.document_concurrency_per_trajectory >= 1,
            "document_concurrency_per_trajectory must be >= 1",
        )
        require(self.max_in_flight_requests >= 1, "max_in_flight_requests must be >= 1")
        require(self.search_mode in {"hybrid", "memories"}, "search_mode must be 'hybrid' or 'memories'")
        require(self.search_limit >= 1, "search_limit must be >= 1")
        require(0.0 <= self.search_threshold <= 1.0, "search_threshold must be in [0, 1]")
        require(self.max_upload_attempts >= 1, "max_upload_attempts must be >= 1")
        require(self.max_search_attempts >= 1, "max_search_attempts must be >= 1")
        require(self.indexing_timeout_seconds > 0, "indexing_timeout_seconds must be > 0")
        require(self.poll_interval_seconds > 0, "poll_interval_seconds must be > 0")
        require(
            self.poll_interval_max_seconds >= self.poll_interval_seconds,
            "poll_interval_max_seconds must be >= poll_interval_seconds",
        )
        require(self.stabilization_seconds >= 0, "stabilization_seconds must be >= 0")
        require(self.max_document_chars >= 1000, "max_document_chars must be >= 1000")
        require(
            self.dreaming == "instant",
            "LongMemEval-V2 benchmark runs require dreaming='instant'; "
            "dynamic processing is timing-dependent and is not supported",
        )
        require(
            self.root_filter_mode in {"self", "none"},
            "root_filter_mode must be 'self' or 'none'",
        )
        require(self.checkpoint_backend == "sqlite", "checkpoint_backend must be 'sqlite'")
        require(self.request_timeout_seconds > 0, "request_timeout_seconds must be > 0")
        require(self.connect_timeout_seconds > 0, "connect_timeout_seconds must be > 0")
        require(self.backoff_base_seconds > 0, "backoff_base_seconds must be > 0")
        require(
            self.backoff_max_seconds >= self.backoff_base_seconds,
            "backoff_max_seconds must be >= backoff_base_seconds",
        )
        require(
            isinstance(self.api_key_env, str) and self.api_key_env.strip() != "",
            "api_key_env must be a non-empty environment variable name",
        )

    # ------------------------------------------------------------------
    # Construction / serialization

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        return tuple(f.name for f in fields(cls))

    @classmethod
    def from_memory_params(cls, params: Mapping[str, Any]) -> "SupermemoryAdapterConfig":
        """Build from a memory_params dict, rejecting unknown keys.

        Runtime-injected keys (workspace paths, tier/domain context) are the
        caller's responsibility and must be stripped before calling this.
        """
        known = set(cls.field_names())
        unknown = sorted(set(params) - known)
        if unknown:
            raise ConfigurationError(
                f"supermemory memory_params contains unknown keys: {unknown}. "
                f"Known keys: {sorted(known)}"
            )
        return cls(**dict(params))

    def to_memory_params(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            out[f.name] = getattr(self, f.name)
        return out

    # ------------------------------------------------------------------
    # Secrets / endpoint resolution (values never stored on the object)

    def resolve_api_key(self) -> str:
        value = os.getenv(self.api_key_env)
        if not value:
            raise MissingSecretError(f"Missing {self.api_key_env}")
        return value

    def resolve_base_url(self) -> str:
        return os.getenv(self.base_url_env) or self.default_base_url

    # ------------------------------------------------------------------
    # Fingerprints

    def ingestion_params_payload(self) -> dict[str, Any]:
        return {
            "max_upload_attempts": self.max_upload_attempts,
            "indexing_timeout_seconds": self.indexing_timeout_seconds,
            "poll_interval_seconds": self.poll_interval_seconds,
            "poll_interval_max_seconds": self.poll_interval_max_seconds,
            "stabilization_seconds": self.stabilization_seconds,
            "max_document_chars": self.max_document_chars,
            "dreaming": self.dreaming,
            "root_filter_mode": self.root_filter_mode,
            "allow_multi_predecessor": self.allow_multi_predecessor,
        }

    def concurrency_payload(self) -> dict[str, Any]:
        return {
            "trajectory_concurrency": self.trajectory_concurrency,
            "document_concurrency_per_trajectory": self.document_concurrency_per_trajectory,
            "max_in_flight_requests": self.max_in_flight_requests,
        }

    def search_params_payload(self) -> dict[str, Any]:
        return {
            "endpoint": "/v4/search",
            "search_mode": self.search_mode,
            "search_limit": self.search_limit,
            "search_threshold": self.search_threshold,
            "rerank": self.rerank,
            "rewrite_query": self.rewrite_query,
            "include_summaries": self.include_summaries,
            "include_chunks": self.include_chunks,
            "include_documents": self.include_documents,
            "include_related_memories": self.include_related_memories,
            "include_retrieved_state_images": self.include_retrieved_state_images,
            "retrieval_normalization_version": RETRIEVAL_NORMALIZATION_VERSION,
        }


def _require_config(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigurationError(message)


def current_repo_commit(repo_root: Path | None = None) -> str:
    """Current fork commit SHA (falls back to the pinned upstream SHA)."""
    root = repo_root or Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        sha = out.stdout.strip()
        if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", sha):
            return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return UPSTREAM_PINNED_COMMIT


@dataclass(frozen=True)
class RunIdentity:
    """Everything that pins one run's identity (plan sections 8.1, 8.2)."""

    run_fingerprint: str
    config_hash: str
    haystack_hash: str
    container_tag: str
    payload: dict[str, Any] = field(repr=False, default_factory=dict)


def haystack_hash(ordered_trajectory_ids: list[str]) -> str:
    return sha256_hex(canonical_json(list(ordered_trajectory_ids)))


def run_fingerprint_payload(
    config: SupermemoryAdapterConfig,
    *,
    tier: str,
    domain: str,
    ordered_trajectory_ids: list[str],
    approach_name: str,
    approach_version: int,
    approach_source_hash: str,
    upstream_commit: str | None = None,
    repo_commit: str | None = None,
) -> dict[str, Any]:
    """Canonical fingerprint payload (plan section 8.1)."""
    if config.fingerprint_includes_repo_commit:
        resolved_repo_commit = repo_commit or current_repo_commit()
    else:
        resolved_repo_commit = "unpinned"
    return {
        "adapter_schema_version": config.adapter_schema_version,
        "upstream_commit": upstream_commit or UPSTREAM_PINNED_COMMIT,
        "repo_commit": resolved_repo_commit,
        "container_namespace": {
            "prefix": config.container_prefix,
            "override": config.container_tag_override,
        },
        "dataset_revision": config.dataset_revision,
        "tier": tier,
        "domain": domain,
        "ordered_trajectory_ids": list(ordered_trajectory_ids),
        "approach": {
            "name": approach_name,
            "version": approach_version,
            "source_hash": approach_source_hash,
        },
        "document_plan_version": DOCUMENT_PLAN_VERSION,
        "splitter_version": SPLITTER_VERSION,
        "concurrency": config.concurrency_payload(),
        "ingestion_params": config.ingestion_params_payload(),
        "search_params": config.search_params_payload(),
    }


def compute_run_identity(
    config: SupermemoryAdapterConfig,
    *,
    tier: str,
    domain: str,
    ordered_trajectory_ids: list[str],
    approach_name: str,
    approach_version: int,
    approach_source_hash: str,
    upstream_commit: str | None = None,
    repo_commit: str | None = None,
) -> RunIdentity:
    payload = run_fingerprint_payload(
        config,
        tier=tier,
        domain=domain,
        ordered_trajectory_ids=ordered_trajectory_ids,
        approach_name=approach_name,
        approach_version=approach_version,
        approach_source_hash=approach_source_hash,
        upstream_commit=upstream_commit,
        repo_commit=repo_commit,
    )
    full_fingerprint = stable_hash(payload)
    config_payload = {k: v for k, v in payload.items() if k != "ordered_trajectory_ids"}
    config_hash = stable_hash(config_payload)
    hh = haystack_hash(ordered_trajectory_ids)
    container = config.container_tag_override or container_tag(
        prefix=config.container_prefix,
        tier=tier,
        domain=domain,
        haystack_hash_hex=hh,
        config_hash_hex=config_hash,
    )
    return RunIdentity(
        run_fingerprint=full_fingerprint,
        config_hash=config_hash,
        haystack_hash=hh,
        container_tag=container,
        payload=payload,
    )


def container_tag(
    *,
    prefix: str,
    tier: str,
    domain: str,
    haystack_hash_hex: str,
    config_hash_hex: str,
) -> str:
    """``{prefix}-{tier}-{domain}-{haystackHash12}-{configHash12}``."""
    tag = f"{prefix}-{tier}-{domain}-{haystack_hash_hex[:12]}-{config_hash_hex[:12]}"
    if not VALID_IDENTIFIER_PATTERN.match(tag):
        raise ConfigurationError(
            f"Computed container tag contains invalid characters: {tag!r}"
        )
    if len(tag) > MAX_IDENTIFIER_LENGTH:
        raise ConfigurationError(
            f"Computed container tag exceeds {MAX_IDENTIFIER_LENGTH} chars: {tag!r}"
        )
    return tag


def custom_id_for_part(
    *,
    run_fingerprint: str,
    trajectory_id: str,
    document_ordinal: int,
    part_index: int,
) -> str:
    """Deterministic remote document identity (plan sections 8.3, 13.1).

    The customId is a pure function of the run fingerprint and the part's
    stable coordinates, so an ambiguous-timeout retry re-sends the same
    customId and the server deduplicates instead of creating a second
    document. The raw coordinates also live in metadata for auditability.
    """
    digest = sha256_hex(
        canonical_json(
            {
                "run": run_fingerprint,
                "trajectory": trajectory_id,
                "ordinal": document_ordinal,
                "part": part_index,
            }
        )
    )
    return f"lme2-{digest[:56]}"


def query_fingerprint(
    config: SupermemoryAdapterConfig,
    *,
    container_tag_value: str,
    run_fingerprint: str,
    query_text: str,
    query_image_hash: str | None,
) -> str:
    """Cache key for one question's search (plan section 19.2)."""
    return stable_hash(
        {
            "container_tag": container_tag_value,
            "run_fingerprint": run_fingerprint,
            "query_text_sha256": sha256_hex(query_text),
            "query_image_hash": query_image_hash,
            "search_params": config.search_params_payload(),
        }
    )
