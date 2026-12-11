#!/usr/bin/env bash
# Stage 2: construct a rubric from contrastive evidence pairs.
#
# Pipeline: select_gold_mislead -> refine_rubric -> score_pairs.
# Manual entrypoint only. It performs no work until you execute it. Run from any
# directory; the script resolves the repository root itself.
set -euo pipefail

usage() {
  cat <<'USAGE'
run_rubric.sh - construct and sanity-check a REVEAL rubric

Required env:
  CONFIG          Dataset config (e.g. configs/examples/videomme.yaml).
  MEM             Offline memory-bank directory used to sample evidence.
  EMBED_API_URL   BGE-M3 + SigLIP embedding service.
  VLM_API_URL     Multimodal answerer endpoint(s) used by select_gold_mislead.
  LLM_API_URL     OpenAI-compatible LLM endpoint(s) for selection/refinement/scoring.
  API_MODEL       Served model id used for the LLM roles.

Optional env:
  PYTHON            Python executable (default: python3).
  RUBRIC_OUT        Rubric output path (default: outputs/rubric/rubric_library.yaml).
  RUBRIC_IN         Existing rubric to continue from; omit to start from the coarse seed.
  PAIRS_OUT         Select-stage diagnostics JSONL (default: outputs/rubric/contrastive_pairs.jsonl).
  CHAINS            Chain JSONL; defaults to <PAIRS_OUT>_chains.jsonl.
  PAIRS             Pair JSONL; defaults to <PAIRS_OUT>_pairs.jsonl.
  SCORE_OUT         Pair-score JSONL (default: <PAIRS_OUT base>.scores.jsonl).
  IDXS              JSON list file of sample_idx values (default: all config samples).
  SAMPLE_LIMIT      Only first N questions (debug).
  SELECT_WORKERS    select_gold_mislead workers (default: 12).
  REFINE_WORKERS    Number of question types refined in parallel (default: 6).
  SCORE_WORKERS     score_pairs workers (default: 16).
  MAX_PER_TYPE      Criteria cap per question type (default: 30).
  SIZE_CAP          Gold REDUCE target (default: 6).
  HARD_CAP          Max gold chunks via answerer growth (default: 8).
  MISLEAD_CAP       Max misleading chunks (default: 4).
  MAX_TOKENS        LLM max tokens for selection/refinement.
  RESUME            1 = reuse existing pair/rubric checkpoints.
  FORCE             1 = overwrite RUBRIC_OUT and remove stale <out>.state.json files.
                    Do not combine FORCE=1 with RESUME=1.
  SKIP_SELECT       1 = reuse CHAINS/PAIRS instead of running select_gold_mislead.
  SKIP_SCORE        1 = stop after refinement.
  NO_IMAGES         1 = text-only score_pairs (recommended quick diagnostic).
  KEYFRAME_DIR      Keyframe root override (default: MEM).
  EXTRA_SELECT_ARGS Extra flags for select_gold_mislead.
  EXTRA_REFINE_ARGS Extra flags for refine_rubric.
  EXTRA_SCORE_ARGS  Extra flags for score_pairs.
  -h, --help        Print this help and exit (no Python import, no model calls).

Examples:
  CONFIG=configs/examples/videomme.yaml MEM=outputs/memory/videomme_long \
  EMBED_API_URL=http://localhost:9000 \
  VLM_API_URL=http://localhost:8000 LLM_API_URL=http://localhost:8001 \
  API_MODEL='your-served-model-id' RUBRIC_OUT=outputs/rubric/constructed.yaml \
  bash scripts/run_rubric.sh
USAGE
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac

die() { echo "run_rubric.sh: ERROR: $*" >&2; exit 2; }
need() { [[ -n "${!1:-}" ]] || die "missing required env $1 (see --help)"; }

PYTHON="${PYTHON:-python3}"
RUBRIC_OUT="${RUBRIC_OUT:-outputs/rubric/rubric_library.yaml}"
PAIRS_OUT="${PAIRS_OUT:-outputs/rubric/contrastive_pairs.jsonl}"
RESUME="${RESUME:-0}"
FORCE="${FORCE:-0}"
SKIP_SELECT="${SKIP_SELECT:-0}"
SKIP_SCORE="${SKIP_SCORE:-0}"

need CONFIG
need MEM
need EMBED_API_URL
need VLM_API_URL
need LLM_API_URL
need API_MODEL

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ -f "$CONFIG" ]] || die "CONFIG not found (resolved from repo root): $CONFIG"
[[ -d "$MEM" ]] || die "MEM not found (resolved from repo root): $MEM"
[[ "$PAIRS_OUT" == *.jsonl ]] || die "PAIRS_OUT must end with .jsonl: $PAIRS_OUT"

PAIRS_BASE="${PAIRS_OUT%.jsonl}"
CHAINS="${CHAINS:-${PAIRS_BASE}_chains.jsonl}"
PAIRS="${PAIRS:-${PAIRS_BASE}_pairs.jsonl}"
SCORE_OUT="${SCORE_OUT:-${PAIRS_BASE}.scores.jsonl}"

if [[ "$FORCE" == "1" && "$RESUME" == "1" ]]; then
  die "FORCE=1 and RESUME=1 are mutually exclusive"
fi
if [[ -e "$RUBRIC_OUT" && "$RESUME" != "1" && "$FORCE" != "1" ]]; then
  die "RUBRIC_OUT already exists: $RUBRIC_OUT (set RESUME=1 to continue or FORCE=1 to overwrite)"
fi
if [[ "$FORCE" == "1" && "$RESUME" != "1" ]]; then
  # A forced fresh run must not inherit checkpoints from an older run.
  rm -f "${RUBRIC_OUT}.state.json" "${PAIRS_OUT}.state.json" "${SCORE_OUT}.state.json"
fi

if [[ "$SKIP_SELECT" == "1" ]]; then
  [[ -f "$PAIRS" ]] || die "SKIP_SELECT=1 but PAIRS not found (resolved from repo root): $PAIRS"
  [[ -f "$CHAINS" ]] || die "SKIP_SELECT=1 but CHAINS not found (resolved from repo root): $CHAINS"
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

mkdir -p "$(dirname "$RUBRIC_OUT")" "$(dirname "$PAIRS_OUT")" "$(dirname "$SCORE_OUT")"

if [[ "$SKIP_SELECT" != "1" ]]; then
  select_args=(
    --out "$PAIRS_OUT"
    --config "$CONFIG"
    --memory-dir "$MEM"
    --embed-api-url "$EMBED_API_URL"
    --vlm-api-url "$VLM_API_URL"
    --llm-api-model "$API_MODEL"
    --workers "${SELECT_WORKERS:-12}"
    --size-cap "${SIZE_CAP:-6}"
    --hard-cap "${HARD_CAP:-8}"
    --mislead-cap "${MISLEAD_CAP:-4}"
  )
  [[ -z "${IDXS:-}" ]] || select_args+=(--idxs "$IDXS")
  [[ -z "${SAMPLE_LIMIT:-}" ]] || select_args+=(--sample-limit "$SAMPLE_LIMIT")
  [[ -z "${MAX_TOKENS:-}" ]] || select_args+=(--max-tokens "$MAX_TOKENS")
  [[ "$RESUME" != "1" ]] || select_args+=(--resume)
  if [[ -n "${EXTRA_SELECT_ARGS:-}" ]]; then
    read -r -a extra <<<"$EXTRA_SELECT_ARGS"
    select_args+=("${extra[@]}")
  fi
  echo "[run_rubric] select_gold_mislead -> $PAIRS_OUT" >&2
  "$PYTHON" -m src.generate_rubric.construct.contrastive_trace.select_gold_mislead "${select_args[@]}"
fi

refine_args=(
  --pairs "$PAIRS"
  --chains "$CHAINS"
  --rubric-out "$RUBRIC_OUT"
  --config "$CONFIG"
  --llm-api-url "$LLM_API_URL"
  --llm-api-model "$API_MODEL"
  --workers "${REFINE_WORKERS:-6}"
  --max-per-type "${MAX_PER_TYPE:-30}"
)
[[ -z "${RUBRIC_IN:-}" ]] || refine_args+=(--rubric-in "$RUBRIC_IN")
[[ -z "${MAX_TOKENS:-}" ]] || refine_args+=(--max-tokens "$MAX_TOKENS")
[[ "$RESUME" != "1" ]] || refine_args+=(--resume)
if [[ -n "${EXTRA_REFINE_ARGS:-}" ]]; then
  read -r -a extra <<<"$EXTRA_REFINE_ARGS"
  refine_args+=("${extra[@]}")
fi
echo "[run_rubric] refine_rubric -> $RUBRIC_OUT" >&2
"$PYTHON" -m src.generate_rubric.construct.contrastive_trace.refine_rubric "${refine_args[@]}"

if [[ "$SKIP_SCORE" == "1" ]]; then
  echo "[run_rubric] SKIP_SCORE=1; stopping after refinement" >&2
  exit 0
fi

score_args=(
  --pairs "$PAIRS"
  --chains "$CHAINS"
  --rubric "$RUBRIC_OUT"
  --config "$CONFIG"
  --llm-api-url "$LLM_API_URL"
  --llm-api-model "$API_MODEL"
  --workers "${SCORE_WORKERS:-16}"
  --out "$SCORE_OUT"
)
if [[ "${NO_IMAGES:-0}" == "1" ]]; then
  score_args+=(--no-images)
else
  score_args+=(--memory-dir "$MEM")
  [[ -z "${KEYFRAME_DIR:-}" ]] || score_args+=(--keyframe-dir "$KEYFRAME_DIR")
fi
[[ "$RESUME" != "1" ]] || score_args+=(--resume)
if [[ -n "${EXTRA_SCORE_ARGS:-}" ]]; then
  read -r -a extra <<<"$EXTRA_SCORE_ARGS"
  score_args+=("${extra[@]}")
fi
echo "[run_rubric] score_pairs -> $SCORE_OUT" >&2
"$PYTHON" -m src.generate_rubric.construct.contrastive_trace.score_pairs "${score_args[@]}"

cat >&2 <<INFO
[run_rubric] done
  rubric: $RUBRIC_OUT
  pairs:  $PAIRS
  chains: $CHAINS
  scores: $SCORE_OUT
INFO
