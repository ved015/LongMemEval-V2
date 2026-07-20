# Supermemory backend for LongMemEval-V2

This fork adds [Supermemory](https://supermemory.ai) as a memory backend
inside the official LongMemEval-V2 harness. The official reader, evaluators,
dataset preparation, aggregation, and leaderboard tooling are untouched; the
adapter owns only trajectory→document conversion, checkpointed ingestion,
retrieval, and provenance.

- Upstream pinned at commit `be15ea6e995462f3391c1a610892df3f67dfa7bd`
  (`upstream` remote → `xiaowu0162/LongMemEval-V2`).
- All new code lives in `supermemory_adapter/`, `memory_modules/supermemory.py`,
  `scripts/supermemory_*.py`, and `evaluation/scripts/*supermemory*.sh`.

## Changes to official code (complete list)

| File | Change |
| --- | --- |
| `memory_modules/memory.py` | one import line registering `SupermemoryMemory` |
| `evaluation/harness.py` | `supermemory` added to the workspace-injection set and to `NONSHARED_PARALLEL_MEMORY_TYPES`; generic per-question reader-output flush/resume (`reader_outputs.jsonl`); generic per-question evaluation cache (`evaluation_cache.jsonl`) |
| `evaluation/run_eval.py` | `supermemory` method registration and config construction |
| `pyproject.toml` | package list includes `supermemory_adapter` |
| `.gitignore` | `.env.local`, checkpoint/artifact directories |

The reader flush and evaluation cache are memory-type-agnostic resume
mechanisms: every successful reader response and evaluator verdict is
persisted immediately and reused on rerun only when its prompt/prediction/
evaluator signature still matches.

## Architecture

```text
Official raw trajectory
        │  memory.insert(trajectory)         (enqueue + official normalization)
        ▼
Selected approach file                       supermemory_adapter/approaches/<name>.py
        │  returns DocumentPlan only         (pure, deterministic, offline)
        ▼
Generic plan validator                       supermemory_adapter/document_plan.py
        │  determinism, unique IDs, acyclic deps, metadata types, duplicates
        ▼
Generic lossless splitter                    supermemory_adapter/splitter.py
        │  parts ≤ max_document_chars, exact-reassembly verified, causal keys
        ▼
Checkpointed ingestion engine                supermemory_adapter/ingestion.py
        │  SQLite WAL checkpoints, worker leases, bounded concurrency,
        │  deterministic customId upserts, filterByMetadata causal scoping,
        │  status polling, reconciliation, resume
        ▼
Supermemory raw document API                 POST /v3/documents or /v3/documents/batch
        ⋮
memory.query(question)                       supermemory_adapter/retrieval.py
        │  one measured POST /v4/search (hybrid), raw artifact saved,
        │  normalization → official text/image MemoryContextItems
        ▼
Official reader → official evaluators → official aggregation
```

### Identity model

- **Run fingerprint** — SHA-256 over the canonical JSON of: adapter schema
  version, pinned upstream commit, dataset revision, tier, domain, ordered
  haystack trajectory IDs, approach `{name, version, module source hash}`,
  document-plan/splitter versions, all concurrency, ingestion, and search
  parameters. Nothing changes silently between resume attempts: any drift is
  a new fingerprint and a refused resume.
- **Container tag** — `lme-v2-{tier}-{domain}-{haystackHash12}-{configHash12}`.
  Every approach/config/haystack combination is fully isolated remotely.
- **customId** — `lme2-<sha256(run_fingerprint, trajectoryId, documentOrdinal,
  partIndex)>`: a pure function of the part's coordinates. The Supermemory API
  deduplicates by customId (same content → skip), so ambiguous-timeout retries
  can never create untracked duplicates.
- **causalKey** — `{trajectoryId}:{documentOrdinal}:{partIndex}` on every
  part; each dependent part carries an AND metadata filter containing the run
  fingerprint, trajectory ID, exact predecessor causal key, and predecessor
  state index when applicable. Document-to-document memory extraction is thus
  scoped to the immediately preceding state in the same trajectory and run.
  `root_filter_mode: "self"` scopes root documents to their own unmatched key,
  i.e. an empty extraction context.

## Setup

```bash
cp .env.example .env.local          # then fill in values
git check-ignore .env.local         # MUST print .env.local
```

Required environment (see `.env.example`): `SUPERMEMORY_API_KEY`,
`SUPERMEMORY_APPROACH`, `SUPERMEMORY_DATASET_REVISION`, `DATA_ROOT`, reader
endpoint/key (`READER_BASE_URL`, `READER_API_KEY`, `READER_MODEL`), and
`OPENAI_API_KEY` for the official LLM evaluators
(default `gpt-5.2`, `medium` reasoning effort — the official configuration).

The reader uses an OpenAI-compatible endpoint. The supplied OpenRouter defaults
select `qwen/qwen3.5-9b`; the existing thinking flag is translated to
OpenRouter's `reasoning.enabled` request field. A Cloudflare credential can be
placed in `READER_API_KEY` instead when `READER_BASE_URL` and `READER_MODEL` are
changed to Cloudflare's exact compatible endpoint and model identifier. Before
scoring, verify that the selected endpoint accepts the official text/image
request shape and context size; a different Qwen checkpoint is a disclosed
benchmark variant, not a reproduction of the official reader condition.

Install the official environment per the top-level README, then prepare and
validate the dataset (`data/download_data.py`, `data/prepare_data.py`,
`data/validate_data.py`). Record the dataset revision you downloaded and pass
it as `SUPERMEMORY_DATASET_REVISION` so it enters the run fingerprint.

## Authoring a conversion approach

The benchmark deliberately ships **no** concrete trajectory→document
conversion strategy: approaches are supplied separately and compared under
identical infrastructure. To add one:

1. Copy `supermemory_adapter/approaches/TEMPLATE.py.example` to
   `supermemory_adapter/approaches/<your_name>.py`.
2. Implement `plan(trajectory, context) -> DocumentPlan`. The context gives
   you the raw trajectory, the official simplified form
   (`{goal, outcome, start_url, actions, states[]}`), absolute screenshot
   paths, tier/domain, and the trajectory's official order.
3. Declare dependencies between documents with `depends_on`; declare parallel
   uploads explicitly with `allow_parallel_upload` (independence is never
   inferred). Use the typed fields (`state_index`, `step`, `screenshot_path`)
   for infra-owned metadata; reserved metadata keys are rejected.
   For a trajectory-level batch approach, set `DocumentPlan.batch_upload=True`;
   every document must have no intra-trajectory dependency and fit in one
   physical part. Set `context_from_previous_trajectory=True` only when batches
   must execute sequentially with predecessor-trajectory ingestion context;
   leave it false for isolated trajectory batches that may run concurrently.
4. Set a unique `name` and integer `version`; bump the version on any
   behavior change (version + module source hash enter the run fingerprint).
5. Declare your retention/leakage invariants in `declared_invariants()`;
   they are printed in the dry-run report.

An approach must be a pure function: the validator calls `plan()` twice and
rejects non-identical output. It must not perform network I/O, know secrets
or container tags, retry, poll, checkpoint, or search.

## Operating procedure

### 1. Preflight (required gate)

```bash
python scripts/supermemory_preflight.py
```

Probes the live account for: ingestion, customId idempotency, readiness
timing, memory-entry visibility, single-key and array-valued
`filterByMetadata` acceptance, done→searchable delay, the configured search
limit, and zero-memory document handling; then cleans up. Redacted artifacts
land in `preflight_artifacts/`; a successful run also atomically updates
`preflight_artifacts/latest_passed.json`. The canary and full benchmark
launchers enforce that this gate matches the API base URL, validates normal
hybrid search without deprecated `include.chunks`, covers the configured
search limit, and is at most 24 hours old (override with
`SUPERMEMORY_PREFLIGHT_MAX_AGE_HOURS`). **Ingestion is blocked until this
passes.** If the measured done→searchable delay is nonzero, set
`stabilization_seconds` accordingly (with the measurement as evidence). Only
enable `allow_multi_predecessor` after verifying array-filter OR semantics.

### 2. Dry run (offline, required before Medium)

```bash
python scripts/supermemory_dry_run.py --data-root "$DATA_ROOT" \
  --tier small --approach "$SUPERMEMORY_APPROACH"
```

Reports questions/haystacks/containers, logical documents, physical parts,
split records, chars/estimated tokens, largest document, screenshot totals,
concurrency, and per-haystack run fingerprints — with zero network calls.

### 3. One-trajectory canary

After adding an approach, ingest exactly one real trajectory into an isolated
container without modifying an official haystack:

```bash
python scripts/supermemory_canary.py \
  --domain enterprise --tier small \
  --question-id <question-id> --trajectory-position 0 \
  --container-tag <fresh-exact-container-tag> \
  --output-dir <fresh-local-checkpoint-directory>
```

This performs ingestion only. Add `--query "..."` for one normal V4 hybrid
search; it never calls the Qwen reader or evaluator. The command prints the
container tag to open in the Supermemory UI and the same command resumes from
its SQLite checkpoint. `--limit 1` on the official runner selects one question
but still retains that question's complete official haystack.

### 4. Small benchmark

```bash
export DATA_ROOT=... OUTPUT_ROOT=runs TIER=small SUPERMEMORY_APPROACH=<name>
evaluation/scripts/run_supermemory.sh
```

Runs web and enterprise sequentially, behind a process-wide limiter within
each domain run, then prints the official `combine_aggregated_metrics.py`
command. Cross-domain process parallelism is intentionally unavailable because
separate Python processes cannot share one limiter.

### 5. Resume after interruption

Resume is the default and is always the same command:

```bash
evaluation/scripts/resume_supermemory.sh
```

Every stage resumes from durable state: ingestion from the SQLite checkpoint
(reconciling in-flight uploads against the remote API by customId), queries
from the per-question artifact cache, reader calls from
`reader_outputs.jsonl`, evaluations from `evaluation_cache.jsonl`.
Aggregation is recomputed deterministically. A changed dataset, approach, or
configuration is refused with a fingerprint mismatch instead of mixing data.

Inspection:

```bash
python scripts/verify_supermemory_resume.py --output-dir runs/supermemory_web_small
python scripts/inspect_supermemory_run.py  --output-dir runs/supermemory_web_small \
    [--failed] [--zero-memory] [--queries] [--events 20] [--trajectory <id>]
```

### 6. Save / load memory state

```bash
# build + save without evaluating:
python evaluation/harness.py ... --memory-config-path evaluation/memory_configs/supermemory.json \
  --save-memory --skip-evaluation
# later, evaluate from the saved state (zero ingestion calls):
python evaluation/harness.py ... --load-memory-dir <out>/memory_state
```

The saved state contains the checkpoint DB, manifests, query artifacts, and
`adapter_state.json` — never API keys. On load the fingerprint is recomputed
and must match.

### 7. Medium benchmark

Medium requires the dry-run report first and an explicit confirmation:

```bash
TIER=medium SUPERMEMORY_CONFIRM_MEDIUM=yes evaluation/scripts/run_supermemory.sh
```

Per-question haystacks get isolated containers keyed by their exact ordered
haystack hash; questions sharing an identical haystack + config share a
container safely (customId dedup makes concurrent ingestion idempotent).
Use `--prompt-build-max-workers N` for bounded cross-container concurrency.

## Configuration reference

All parameters live in one validated object
(`supermemory_adapter/config.py:SupermemoryAdapterConfig`) and are part of
the run fingerprint. Set them via `--supermemory-config-json overrides.json`
on `run_eval.py`, or in `memory_params` when invoking `harness.py` directly.

| Field | Default | Notes |
| --- | --- | --- |
| `approach` | — (required) | registered approach name |
| `approach_version` | null | optional pin; mismatch fails fast |
| `container_prefix` | `lme-v2` | |
| `container_tag_override` | `null` | Optional exact container tag; must be a fresh namespace for the run. |
| `dataset_revision` | `unspecified` | placeholder only; canary/full launchers require an exact snapshot revision |
| `trajectory_concurrency` | 4 | independent trajectories per container |
| `document_concurrency_per_trajectory` | 1 | >1 only affects explicitly parallel documents |
| `max_in_flight_requests` | 16 | process-wide HTTP cap shared across containers in the same Python process |
| `search_mode` | `hybrid` | V4 `/v4/search` |
| `search_limit` | 100 | verify with preflight; disclose the API max if lower |
| `search_threshold` | 0.3 | |
| `rerank`, `rewrite_query` | false | |
| `include_summaries/chunks/documents` | true | `include_chunks` retains independent chunk results from normal hybrid mode; deprecated API `include.chunks` is never sent; `include_documents` supplies provenance |
| `include_related_memories` | false | |
| `include_retrieved_state_images` | true | screenshot image context items |
| `max_upload_attempts` | 8 | |
| `indexing_timeout_seconds` | 1800 | |
| `poll_interval_seconds` / `_max` | 2 / 15 | exponential poll backoff |
| `stabilization_seconds` | 0 | set only from preflight measurement |
| `max_document_chars` | 200000 | splitter limit; confirm via preflight |
| `dreaming` | `instant` | required; dynamic grouping is rejected because it is timing-dependent and has a separate readiness lifecycle |
| `root_filter_mode` | `self` | root docs extract with an empty memory context; `none` sends no filter |
| `allow_multi_predecessor` | false | enable only after preflight verifies array-filter semantics |
| `record_memory_counts` | true | zero-memory diagnostics via `/v3/documents/documents/by-ids` |
| `resume` | true | |
| `force_new_run` | false | a new run requires a fresh output directory either way |
| `fingerprint_includes_repo_commit` | false | set true to make any commit invalidate containers (frozen runs) |
| `api_key_env` | `SUPERMEMORY_API_KEY` | env var *name*; the value is never persisted |

Concurrency values are placeholders until tuned through live canaries
(plan §7); freeze them before a reported run.

## Artifacts

Per harness output directory:

```text
<output>/run_args.json                        official harness args
<output>/runtime_inputs/                      questions/haystack/memory config
<output>/memory_workspace/shared/supermemory_state/
    checkpoint.sqlite3                        runs/trajectories/documents/queries/events
    run_manifest.json                         fingerprint payload, container, approach
    ingestion_summary.json                    wall-clock, attempts, API calls, observed request concurrency/throttling
    queries/<question_id>.raw.json            complete raw V4 response + timing
    queries/<question_id>.normalized.json     context items + evidence provenance
<output>/reader_outputs.jsonl                 per-question reader responses (resume)
<output>/evaluation_cache.jsonl               per-question evaluator verdicts (resume)
<output>/per_question.jsonl                   official per-question records
<output>/aggregated_metrics.json              official aggregate (headline numbers)
```

Official metrics come only from the official aggregation. Supermemory
diagnostics (documents/parts uploaded, retries, zero-memory counts, memory
vs chunk result distribution, screenshots attached, cache hits) are exposed
separately via `memory_post_query_metadata`, `ingestion_summary.json`, and
the inspect script — never mixed into the official accuracy number.

## Security

- Secrets come only from environment variables / `.env.local` (gitignored);
  configs and manifests store env-var *names*.
- A repo-wide guard (`assert_no_secret_values`) refuses to persist any
  secret-looking value in configs, manifests, or saved state; HTTP errors
  carry truncated, header-free bodies; artifacts pass through `redact()`.
- Missing keys fail as `Missing SUPERMEMORY_API_KEY` — no partial values.

## Disclosed limitations and decisions

- **V4 search does not accept image queries.** Question images are never used
  for retrieval; the official harness still sends them to the Qwen reader.
  Recorded in every run manifest (`query_image_used_for_search: false`).
- **Retrieved screenshots** are attached from local disk when a result's
  `screenshotPath` metadata resolves; raw images are not indexed remotely.
  Direct image ingestion, if adopted, must be a separately versioned method.
- **`search_limit` 100** is the intended configuration; the preflight verifies
  the account's actual maximum, which must be disclosed if lower. Token-budget
  enforcement (200K) remains the official harness's job.
- **`dreaming: "instant"`** is required for deterministic causal scoping and
  bills one extra operation per document. `dynamic` grouping is rejected.
- **Root-document extraction scope** defaults to `self` (empty context) so no
  cross-trajectory context can leak into a chain root; `none` reproduces the
  service's default behavior and is configurable + fingerprinted.
- **`fingerprint_includes_repo_commit`** defaults to false (adapter behavior
  is pinned via schema/plan/splitter/normalization versions and the approach
  source hash; the actual commit is always recorded in the run manifest).
  Set it true to make the fingerprint maximally strict for a reported run.
- **Multi-predecessor document graphs** are rejected until the preflight
  confirms array-valued `filterByMetadata` OR semantics on the target account.

## Offline test suite

```bash
python -m pytest tests/supermemory/ -q
```

Covers: lossless splitting and exact reassembly, deterministic fingerprints
and container tags, plan validation (cycles, duplicates, reserved keys,
non-determinism), crash-safe checkpoint transitions, idempotent rerun with
zero duplicate uploads, ambiguous-timeout reconciliation, interruption →
resume, concurrency 1 vs N structural equality, cross-trajectory causal
isolation, search normalization/dedup/caching, and the full Memory
backend contract (insert/query/save/load/reconcile) against a fake
Supermemory service.
