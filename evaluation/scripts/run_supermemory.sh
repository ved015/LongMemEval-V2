#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
METHOD="supermemory"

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
  echo "  python scripts/supermemory_dry_run.py --data-root \"$DATA_ROOT_VALUE\" --tier medium --approach \"$SUPERMEMORY_APPROACH\"" >&2
  echo "Then re-run with SUPERMEMORY_CONFIRM_MEDIUM=yes" >&2
  exit 2
fi

# The two Small domains use separate containers and may run concurrently; the
# process-wide request limiter inside each run protects the account. This
# wrapper runs them sequentially by default for simpler operator output; use
# SUPERMEMORY_PARALLEL_DOMAINS=yes to run both at once.
run_domain() {
  local domain="$1"
  shift
  python "$REPO_ROOT/evaluation/run_eval.py" \
    --method "$METHOD" \
    --data-root "$DATA_ROOT_VALUE" \
    --domain "$domain" \
    --tier "$TIER_VALUE" \
    --output-dir "$OUTPUT_ROOT_VALUE/${METHOD}_${domain}_${TIER_VALUE}" \
    "$@"
}

shift_args=("$@")
if [[ "${SUPERMEMORY_PARALLEL_DOMAINS:-no}" == "yes" ]]; then
  run_domain web "${shift_args[@]}" &
  WEB_PID=$!
  run_domain enterprise "${shift_args[@]}" &
  ENT_PID=$!
  wait "$WEB_PID"
  wait "$ENT_PID"
else
  for domain in web enterprise; do
    run_domain "$domain" "${shift_args[@]}"
  done
fi

echo
echo "Combine domain metrics with:"
echo "  python leaderboard/combine_aggregated_metrics.py \\"
echo "    $OUTPUT_ROOT_VALUE/${METHOD}_enterprise_${TIER_VALUE}/aggregated_metrics.json \\"
echo "    $OUTPUT_ROOT_VALUE/${METHOD}_web_${TIER_VALUE}/aggregated_metrics.json \\"
echo "    -o $OUTPUT_ROOT_VALUE/${METHOD}_${TIER_VALUE}_combined_metrics.json"
