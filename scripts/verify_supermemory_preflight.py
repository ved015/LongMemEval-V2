#!/usr/bin/env python3
"""Verify that a recent passing preflight covers the configured live run."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from supermemory_adapter.config import load_dotenv_local  # noqa: E402
from supermemory_adapter.errors import ConfigurationError  # noqa: E402
from supermemory_adapter.preflight_gate import validate_preflight_gate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--search-limit", type=int, default=None)
    parser.add_argument("--config-json", default=None)
    parser.add_argument("--max-age-hours", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    load_dotenv_local(REPO_ROOT)
    args = parse_args()
    config_json = args.config_json or os.getenv("SUPERMEMORY_CONFIG_JSON")
    overrides: dict = {}
    if config_json:
        path = Path(config_json).expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise SystemExit("SUPERMEMORY_CONFIG_JSON must contain a JSON object")
        overrides = payload
    search_limit = args.search_limit or int(overrides.get("search_limit", 100))
    base_url = (
        args.base_url
        or os.getenv("SUPERMEMORY_BASE_URL")
        or "https://api.supermemory.ai"
    )
    max_age_hours = args.max_age_hours or float(
        os.getenv("SUPERMEMORY_PREFLIGHT_MAX_AGE_HOURS", "24")
    )
    try:
        report = validate_preflight_gate(
            repo_root=REPO_ROOT,
            base_url=base_url,
            required_search_limit=search_limit,
            max_age_hours=max_age_hours,
        )
    except ConfigurationError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(
        "Preflight gate passed: "
        f"{report['generated_at_utc']} base_url={report['base_url']} "
        f"search_limit>={search_limit}"
    )


if __name__ == "__main__":
    main()
