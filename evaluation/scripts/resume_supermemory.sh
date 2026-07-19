#!/usr/bin/env bash
set -euo pipefail

# Resuming a supermemory run is the same command as starting it: the adapter's
# checkpoint database makes ingestion, queries, reader calls, and evaluations
# idempotent. This wrapper exists so the resume command printed by an
# interrupted run is explicit and obvious.
#
# Before resuming, you can inspect what resume will do:
#   python scripts/verify_supermemory_resume.py --output-dir runs/supermemory_web_small
#   python scripts/inspect_supermemory_run.py  --output-dir runs/supermemory_web_small

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run_supermemory.sh" "$@"
