#!/usr/bin/env bash
# Diagnostic Direct-sufficiency arm (future comparison entrypoint).
#
# This is NOT the REVEAL mainline. It is rubric-content-free, while retrieval,
# planner, online memory, keyframe routing, the answerer and the shared final
# relevance-only evidence rerank are unchanged. Only the
# sufficiency verifier is replaced by the extracted holistic direct prompt
# (experiments/verifier_sources.py:DirectSufficiencyVerifier), and the runtime
# rubric YAML is neither loaded nor sent to a model.
#
# Manual entrypoint only. Run from any directory; the script resolves the
# repository root itself and does no Python import or model call on --help.
set -euo pipefail

usage() {
  cat <<'USAGE'
run_eval_direct.sh - run the diagnostic Direct-sufficiency arm

Required env:
  MEM            Offline memory-bank directory produced by run_build.sh.
  VLM_API_URL    Comma-separated OpenAI-compatible VLM base URL(s).
  LLM_API_URL    Comma-separated OpenAI-compatible LLM base URL(s).
  API_MODEL      Served model id (used unless per-role overrides are set).

Optional env:
  CONFIG            Dataset config (default: configs/examples/videomme.yaml).
  PYTHON            Python executable (default: python3).
  OUT               Result JSONL path (default: eval.output_dir/direct_sufficiency.jsonl).
  PIPELINE_NAME     Resume tag (default: direct_sufficiency).
  VLM_API_MODEL     VLM served id override (default: API_MODEL).
  LLM_API_MODEL     LLM/planner served id override (default: API_MODEL).
  VERIFIER_API_URL  Verifier endpoint(s); default: LLM_API_URL.
  VERIFIER_API_MODEL Verifier served id; default: LLM_API_MODEL.
  EMBED_API_URL     BGE-M3 embedding service; omit to load BGE-M3 locally.
  BGE_GPU           Local BGE-M3 device (default: cuda:0).
  WORKERS           Parallel questions (default: 1).
  MAX_ITER          Override reveal_loop.max_iter.
  SAMPLE_START      Inclusive lower bound on sample_idx.
  SAMPLE_END        Exclusive upper bound on sample_idx.
  SAMPLE_INDICES_FILE  JSONL/text file with sample_idx values.
  FILTER_FROM       JSONL with video_id keys; only run those videos.
  NO_KEYFRAMES      1 = do not load keyframe images for the answerer.
  FINAL_TOP_K       Chunks retrieved per query/scan (default: 8).
  COARSE_TOP_K      Coarse L1 candidates (default: max(8, FINAL_TOP_K)).
  L1_POOL_CAP       L1 merged-pool cap (default: 8).
  L2_CAP            L2 merged-pool cap (default: 4).
  L3_CAP            L3 merged-pool cap (default: 2).
  DIRECT_RERANK     1 = keep shared final evidence rerank (default); 0 = disable.
  EXTRA_EVAL_ARGS   Extra whitespace-separated flags passed to the arm CLI.
  -h, --help        Print this help and exit (no Python import, no model calls).

Notes:
  - REVEAL_SUFFICIENCY_AGG is not used by the direct verifier.
  - The rubric path is not required and REVEAL_RUBRIC_PATH is unset for this run.
  - Do not report this arm as REVEAL or as a rubric-free reproduction of the
    paper's M_direct row; see docs/REPRODUCTION.md.

Example:
  MEM=outputs/memory/videomme_long \
  VLM_API_URL=http://localhost:8000 LLM_API_URL=http://localhost:8001 \
  API_MODEL='your-served-model-id' OUT=outputs/results/videomme/direct_sufficiency.jsonl \
  bash scripts/run_eval_direct.sh
USAGE
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac

die() { echo "run_eval_direct.sh: ERROR: $*" >&2; exit 2; }
need() { [[ -n "${!1:-}" ]] || die "missing required env $1 (see --help)"; }

CONFIG="${CONFIG:-configs/examples/videomme.yaml}"
PYTHON="${PYTHON:-python3}"
BGE_GPU="${BGE_GPU:-cuda:0}"
WORKERS="${WORKERS:-1}"

need MEM
need VLM_API_URL
need LLM_API_URL
need API_MODEL

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ -f "$CONFIG" ]] || die "CONFIG not found (resolved from repo root): $CONFIG"
[[ -d "$MEM" ]] || die "MEM not found (resolved from repo root): $MEM"

unset REVEAL_RUBRIC_PATH

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

VLM_API_MODEL="${VLM_API_MODEL:-$API_MODEL}"
LLM_API_MODEL="${LLM_API_MODEL:-$API_MODEL}"

args=(
  --config "$CONFIG"
  --memory-dir "$MEM"
  --vlm-api-url "$VLM_API_URL"
  --vlm-api-model "$VLM_API_MODEL"
  --llm-api-url "$LLM_API_URL"
  --llm-api-model "$LLM_API_MODEL"
  --workers "$WORKERS"
)

if [[ -n "${VERIFIER_API_URL:-}" ]]; then
  args+=(--verifier-api-url "$VERIFIER_API_URL")
  args+=(--verifier-api-model "${VERIFIER_API_MODEL:-$LLM_API_MODEL}")
fi

if [[ -n "${EMBED_API_URL:-}" ]]; then
  args+=(--embed-api-url "$EMBED_API_URL")
else
  args+=(--bge-gpu "$BGE_GPU")
fi

[[ -z "${OUT:-}" ]] || args+=(--out "$OUT")
[[ -z "${PIPELINE_NAME:-}" ]] || args+=(--pipeline-name "$PIPELINE_NAME")
[[ -z "${MAX_ITER:-}" ]] || args+=(--max-iter "$MAX_ITER")
[[ -z "${SAMPLE_START:-}" ]] || args+=(--sample-start "$SAMPLE_START")
[[ -z "${SAMPLE_END:-}" ]] || args+=(--sample-end "$SAMPLE_END")
[[ -z "${SAMPLE_INDICES_FILE:-}" ]] || args+=(--sample-indices-file "$SAMPLE_INDICES_FILE")
[[ -z "${FILTER_FROM:-}" ]] || args+=(--filter-from "$FILTER_FROM")
[[ "${NO_KEYFRAMES:-0}" != "1" ]] || args+=(--no-keyframes)

[[ -z "${FINAL_TOP_K:-}" ]] || args+=(--final-top-k "$FINAL_TOP_K")
[[ -z "${COARSE_TOP_K:-}" ]] || args+=(--coarse-top-k "$COARSE_TOP_K")
[[ -z "${L1_POOL_CAP:-}" ]] || args+=(--l1-pool-cap "$L1_POOL_CAP")
[[ -z "${L2_CAP:-}" ]] || args+=(--l2-cap "$L2_CAP")
[[ -z "${L3_CAP:-}" ]] || args+=(--l3-cap "$L3_CAP")
[[ "${DIRECT_RERANK:-1}" == "1" ]] || args+=(--no-rubric-rerank)

if [[ -n "${EXTRA_EVAL_ARGS:-}" ]]; then
  read -r -a extra <<<"$EXTRA_EVAL_ARGS"
  args+=("${extra[@]}")
fi

cat >&2 <<INFO
[run_eval_direct] DIAGNOSTIC Direct-sufficiency arm (not REVEAL mainline)
[run_eval_direct] verifier=historical_direct_binary_no_rubric rubric_used=false
[run_eval_direct] shared final evidence rerank=${DIRECT_RERANK:-1} (question/options/evidence only)
[run_eval_direct] config=$CONFIG
[run_eval_direct] memory=$MEM
[run_eval_direct] out=${OUT:-<config eval.output_dir>/direct_sufficiency.jsonl}
[run_eval_direct] budget final_top_k=${FINAL_TOP_K:-8} coarse_top_k=${COARSE_TOP_K:-<max(8,final)>} \
l1/l2/l3=${L1_POOL_CAP:-8}/${L2_CAP:-4}/${L3_CAP:-2}
INFO

exec "$PYTHON" experiments/direct_sufficiency.py "${args[@]}"
