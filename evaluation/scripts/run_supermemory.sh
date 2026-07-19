#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
METHOD="supermemory"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD="$PYTHON_BIN"
elif command -v python >/dev/null 2>&1; then
  PYTHON_CMD="$(command -v python)"
elif [[ -x "$REPO_ROOT/.venv-dev/bin/python" ]]; then
  PYTHON_CMD="$REPO_ROOT/.venv-dev/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_CMD="$(command -v python3)"
else
  echo "No Python interpreter found; activate the official environment or set PYTHON_BIN" >&2
  exit 2
fi

# Load .env.local (never committed) without overriding existing env vars.
if [[ -f "$REPO_ROOT/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env.local"
  set +a
fi

DATA_ROOT_VALUE="${DATA_ROOT:?Set DATA_ROOT to the LongMemEval-V2 dataset directory}"
OUTPUT_ROOT_VALUE="${OUTPUT_ROOT:-runs}"
TIER_VALUE="${TIER:-small}"

if [[ -z "${SUPERMEMORY_API_KEY:-}" ]]; then
  echo "Missing SUPERMEMORY_API_KEY" >&2
  exit 2
fi
if [[ -z "${SUPERMEMORY_APPROACH:-}" ]]; then
  echo "Missing SUPERMEMORY_APPROACH (name of a registered conversion approach)" >&2
  exit 2
fi
if [[ -z "${SUPERMEMORY_DATASET_REVISION:-}" || "${SUPERMEMORY_DATASET_REVISION}" == "unspecified" ]]; then
  echo "Missing SUPERMEMORY_DATASET_REVISION (exact dataset snapshot/revision)" >&2
  exit 2
fi
if [[ -z "${READER_BASE_URL:-}" || -z "${READER_MODEL:-}" ]]; then
  echo "Missing READER_BASE_URL or READER_MODEL" >&2
  exit 2
fi
READER_KEY_ENV_NAME="${READER_API_KEY_ENV:-READER_API_KEY}"
if [[ -z "${!READER_KEY_ENV_NAME:-}" ]]; then
  echo "Missing reader key in $READER_KEY_ENV_NAME" >&2
  exit 2
fi
EVALUATOR_KEY_ENV_NAME="${EVALUATOR_API_KEY_ENV:-OPENAI_API_KEY}"
if [[ -z "${!EVALUATOR_KEY_ENV_NAME:-}" ]]; then
  echo "Missing evaluator key in $EVALUATOR_KEY_ENV_NAME" >&2
  exit 2
fi

"$PYTHON_CMD" "$REPO_ROOT/scripts/verify_supermemory_preflight.py"

for arg in "$@"; do
  case "$arg" in
    --method|--method=*|--data-root|--data-root=*|--domain|--domain=*|--tier|--tier=*|--output-dir|--output-dir=*)
      echo "This wrapper owns --method, --data-root, --domain, --tier, and --output-dir. Set DATA_ROOT, TIER, or OUTPUT_ROOT instead." >&2
      exit 2
      ;;
  esac
done

if [[ "$TIER_VALUE" == "medium" && "${SUPERMEMORY_CONFIRM_MEDIUM:-}" != "yes" ]]; then
  echo "Medium ingestion requires an explicit dry-run review first:" >&2
  echo "  $PYTHON_CMD scripts/supermemory_dry_run.py --data-root \"$DATA_ROOT_VALUE\" --tier medium --approach \"$SUPERMEMORY_APPROACH\"" >&2
  echo "Then re-run with SUPERMEMORY_CONFIRM_MEDIUM=yes" >&2
  exit 2
fi

# Domains run sequentially. Separate Python processes cannot share the
# process-wide request limiter, so this wrapper does not offer unsafe
# cross-process parallel domain ingestion.
run_domain() {
  local domain="$1"
  shift
  "$PYTHON_CMD" "$REPO_ROOT/evaluation/run_eval.py" \
    --method "$METHOD" \
    --data-root "$DATA_ROOT_VALUE" \
    --domain "$domain" \
    --tier "$TIER_VALUE" \
    --output-dir "$OUTPUT_ROOT_VALUE/${METHOD}_${domain}_${TIER_VALUE}" \
    "$@"
}

shift_args=("$@")
for domain in web enterprise; do
  run_domain "$domain" "${shift_args[@]}"
done

echo
echo "Combine domain metrics with:"
echo "  $PYTHON_CMD leaderboard/combine_aggregated_metrics.py \\"
echo "    $OUTPUT_ROOT_VALUE/${METHOD}_enterprise_${TIER_VALUE}/aggregated_metrics.json \\"
echo "    $OUTPUT_ROOT_VALUE/${METHOD}_web_${TIER_VALUE}/aggregated_metrics.json \\"
echo "    -o $OUTPUT_ROOT_VALUE/${METHOD}_${TIER_VALUE}_combined_metrics.json"
