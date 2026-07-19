"""Validation for the live Supermemory capability-preflight gate."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .errors import ConfigurationError
from .manifests import read_json

PREFLIGHT_ARTIFACT_SCHEMA_VERSION = 2
LATEST_PASSED_PREFLIGHT = "latest_passed.json"


def _normalized_base_url(value: str) -> str:
    return value.strip().rstrip("/")


def _parse_utc(value: object) -> datetime:
    if not isinstance(value, str) or not value:
        raise ConfigurationError("Preflight gate is missing generated_at_utc")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ConfigurationError("Preflight gate has an invalid timestamp") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def validate_preflight_gate(
    *,
    repo_root: Path,
    base_url: str,
    required_search_limit: int,
    max_age_hours: float,
) -> dict[str, Any]:
    """Return the latest passing report or fail before live benchmark work."""
    gate_path = repo_root / "preflight_artifacts" / LATEST_PASSED_PREFLIGHT
    if not gate_path.exists():
        raise ConfigurationError(
            "No passing Supermemory preflight gate exists. Run "
            "python scripts/supermemory_preflight.py before ingestion."
        )
    report = read_json(gate_path)
    if not isinstance(report, dict):
        raise ConfigurationError(f"Preflight gate is not a JSON object: {gate_path}")
    if report.get("artifact_schema_version") != PREFLIGHT_ARTIFACT_SCHEMA_VERSION:
        raise ConfigurationError(
            "Preflight gate uses an obsolete artifact schema; rerun the preflight"
        )
    if report.get("all_passed") is not True:
        raise ConfigurationError("Latest preflight gate is not passing")
    if _normalized_base_url(str(report.get("base_url") or "")) != _normalized_base_url(
        base_url
    ):
        raise ConfigurationError(
            "Preflight base URL does not match SUPERMEMORY_BASE_URL; rerun the preflight"
        )

    search_contract = report.get("search_contract")
    if not isinstance(search_contract, Mapping) or not (
        search_contract.get("search_mode") == "hybrid"
        and search_contract.get("deprecated_include_chunks") is False
        and search_contract.get("standalone_chunks_expected") is True
    ):
        raise ConfigurationError(
            "Preflight did not validate the current normal-hybrid search contract"
        )

    limit_check = next(
        (
            check
            for check in report.get("checks", [])
            if isinstance(check, Mapping) and check.get("check") == "search_limit_accepted"
        ),
        None,
    )
    tested_limit = limit_check.get("requested_limit") if limit_check else None
    if (
        not limit_check
        or limit_check.get("ok") is not True
        or not isinstance(tested_limit, int)
        or tested_limit < required_search_limit
    ):
        raise ConfigurationError(
            f"Preflight search limit {tested_limit!r} does not cover configured "
            f"search_limit={required_search_limit}"
        )

    generated_at = _parse_utc(report.get("generated_at_utc"))
    age_hours = (datetime.now(timezone.utc) - generated_at).total_seconds() / 3600
    if age_hours < 0 or age_hours > max_age_hours:
        raise ConfigurationError(
            f"Passing preflight is {age_hours:.1f} hours old; maximum is "
            f"{max_age_hours:g}. Rerun the preflight."
        )
    return report
