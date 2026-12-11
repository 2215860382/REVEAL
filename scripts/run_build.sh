#!/usr/bin/env bash
# Stage 1: build the offline video memory bank.
#
# Manual entrypoint only. It performs no work until you execute it. Run from any
# directory; the script resolves the repository root itself.
set -euo pipefail

usage() {
  cat <<'USAGE'
run_build.sh - build the REVEAL offline memory bank

Required env:
  MEM          Output memory-bank directory used later by eval.
  API_URL      Comma-separated OpenAI-compatible VLM base URL(s).
  API_MODEL    Served VLM model id.
  SIGLIP_MODEL Local SigLIP model path, unless NO_VISUAL=1 or SIGLIP_API_URL is set.

Optional env:
  CONFIG            Dataset config (default: configs/examples/videomme.yaml).
  PYTHON            Python executable (default: python3).
  THETA             Adjacent-frame cosine threshold (default: 0.8).
  GROUP_MODE        adjacent | anchor (default: adjacent).
  FPS               Frame sampling rate (default: 1.0).
  N_MAX             Max frames per similarity group (default: 30).
  EMIT_MULTILAYER   1 = also build L2/L3 multilayer bank (default: 1).
  SINGLE_MEM        Single-layer intermediate dir (default: <MEM>_single).
  FRAME_MODE        reference | hardlink | copy | symlink (default: copy).
  SIGLIP_API_URL    Existing SigLIP service instead of a local model.
  SIGLIP_GPU        Local SigLIP device (default: cuda:0).
  EMBED_API_URL     Existing BGE-M3 embedding service; omit for a local BGE-M3.
  BGE_GPU           Local BGE-M3 device (default: cuda:0).
  SUMMARY_API_URL   LLM endpoint(s) for L2/L3 summaries (default: API_URL).
  SUMMARY_API_MODEL Served model id for summaries (default: API_MODEL).
  API_CONCURRENCY   Concurrent VLM calls (default: 16).
  NO_VISUAL         1 = text-only build; skips frame extraction and SigLIP.
  EXTRA_BUILD_ARGS  Extra whitespace-separated flags passed to the builder.
  -h, --help        Print this help and exit (no Python import, no model calls).

Examples:
  MEM=outputs/memory/videomme_long \
  API_URL=http://localhost:8000 API_MODEL='your-served-model-id' \
  SIGLIP_MODEL=./models/siglip-large-patch16-384 \
  bash scripts/run_build.sh

  CONFIG=configs/examples/lvbench.yaml MEM=outputs/memory/lvbench \
  API_URL=http://localhost:8000 API_MODEL='your-served-model-id' \
  NO_VISUAL=1 EMIT_MULTILAYER=0 bash scripts/run_build.sh
USAGE
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac

die() { echo "run_build.sh: ERROR: $*" >&2; exit 2; }
need() { [[ -n "${!1:-}" ]] || die "missing required env $1 (see --help)"; }

CONFIG="${CONFIG:-configs/examples/videomme.yaml}"
PYTHON="${PYTHON:-python3}"
THETA="${THETA:-0.8}"
GROUP_MODE="${GROUP_MODE:-adjacent}"
FPS="${FPS:-1.0}"
N_MAX="${N_MAX:-30}"
EMIT_MULTILAYER="${EMIT_MULTILAYER:-1}"
FRAME_MODE="${FRAME_MODE:-copy}"
SIGLIP_GPU="${SIGLIP_GPU:-cuda:0}"
BGE_GPU="${BGE_GPU:-cuda:0}"
API_CONCURRENCY="${API_CONCURRENCY:-16}"
NO_VISUAL="${NO_VISUAL:-0}"

need MEM
need API_URL
need API_MODEL

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ -f "$CONFIG" ]] || die "CONFIG not found (resolved from repo root): $CONFIG"
if [[ "$NO_VISUAL" != "1" && -z "${SIGLIP_API_URL:-}" ]]; then
  need SIGLIP_MODEL
  [[ -e "$SIGLIP_MODEL" ]] || die "SIGLIP_MODEL not found (resolved from repo root): $SIGLIP_MODEL"
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ "$EMIT_MULTILAYER" == "1" ]]; then
  SINGLE_MEM="${SINGLE_MEM:-${MEM}_single}"
  [[ "$SINGLE_MEM" != "$MEM" ]] || die "SINGLE_MEM must differ from MEM when EMIT_MULTILAYER=1"
else
  SINGLE_MEM="${SINGLE_MEM:-$MEM}"
fi

mkdir -p "$SINGLE_MEM" "$(dirname "$MEM")"

args=(
  --config "$CONFIG"
  --api-url "$API_URL"
  --api-model "$API_MODEL"
  --api-concurrency "$API_CONCURRENCY"
  --out-dir "$SINGLE_MEM"
  --theta "$THETA"
  --group-mode "$GROUP_MODE"
  --fps "$FPS"
  --n-max "$N_MAX"
)

if [[ "$NO_VISUAL" == "1" ]]; then
  args+=(--no-visual)
elif [[ -n "${SIGLIP_API_URL:-}" ]]; then
  args+=(--siglip-api-url "$SIGLIP_API_URL")
else
  args+=(--siglip-model "$SIGLIP_MODEL" --siglip-gpu "$SIGLIP_GPU")
fi

if [[ -n "${EMBED_API_URL:-}" ]]; then
  args+=(--embed-api-url "$EMBED_API_URL")
else
  args+=(--bge-gpu "$BGE_GPU")
fi

if [[ "$EMIT_MULTILAYER" == "1" ]]; then
  args+=(--emit-multilayer --multilayer-out-dir "$MEM")
  args+=(--frame-mode "$FRAME_MODE" --no-include-raw)
  [[ -z "${SUMMARY_API_URL:-}" ]] || args+=(--summary-api-url "$SUMMARY_API_URL")
  [[ -z "${SUMMARY_API_MODEL:-}" ]] || args+=(--summary-api-model "$SUMMARY_API_MODEL")
fi

if [[ -n "${EXTRA_BUILD_ARGS:-}" ]]; then
  # Intentional word splitting: EXTRA_BUILD_ARGS is a short flag list.
  read -r -a extra <<<"$EXTRA_BUILD_ARGS"
  args+=("${extra[@]}")
fi

cat >&2 <<INFO
[run_build] config=$CONFIG
[run_build] single-layer=$SINGLE_MEM
[run_build] eval bank=$MEM (multilayer=$EMIT_MULTILAYER)
[run_build] grouping theta=$THETA mode=$GROUP_MODE
INFO

exec "$PYTHON" -m src.build_memory.build_single_similarity "${args[@]}"
