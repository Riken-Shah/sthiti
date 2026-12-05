#!/usr/bin/env bash
# Run or resume a WikiBigEdit continual stream (Sthiti or LoRA baseline) on any 24 GB+ GPU.
#
# Examples:
#   FAST=1 bash scripts/runpod_run.sh 0.8b 10000                 # Sthiti 0.8B 0 -> 10K (~25-35 min on RTX 4090/5090)
#   FAST=1 bash scripts/runpod_run.sh 4b   10000                 # Sthiti 4B   0 -> 10K (~40-65 min on RTX 4090/5090)
#   METHOD=lora bash scripts/runpod_run.sh 0.8b 10000            # LoRA baseline on the exact same rows.jsonl
#   METHOD=lora REPLAY=16 bash scripts/runpod_run.sh 0.8b 10000  # LoRA + replay baseline on the exact same rows.jsonl
#   FAST=1 bash scripts/runpod_run.sh 0.8b 20000                 # resumes 10K -> 20K

set -euo pipefail

SIZE="${1:?usage: $0 <0.8b|4b> [stop_at=10000] [stream_total=50000]}"
STOP_AT="${2:-10000}"
TOTAL="${3:-50000}"
FAST="${FAST:-0}"
METHOD="${METHOD:-sthiti}"
REPLAY="${REPLAY:-0}"

case "$SIZE" in
  0.8b|0.8B) MODEL="Qwen/Qwen3.5-0.8B"; STHITI_TAG="stream_q08" ;;
  4b|4B)     MODEL="Qwen/Qwen3.5-4B";   STHITI_TAG="stream_q4b" ;;
  *) echo "Unknown size '$SIZE' (expected 0.8b or 4b)" >&2; exit 1 ;;
esac

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STREAM_DIR="${STREAM_DIR:-/workspace/runs/$STHITI_TAG}"

if [ "$METHOD" = "lora" ]; then
  LORA_TAG="${STHITI_TAG/stream_/lora_}"
  if [ "$REPLAY" -gt 0 ]; then
    LORA_TAG="${LORA_TAG}_replay${REPLAY}"
  fi
  OUT_DIR="${OUT_DIR:-/workspace/runs/$LORA_TAG}"
else
  OUT_DIR="${OUT_DIR:-$STREAM_DIR}"
fi

LOG_FILE="${OUT_DIR}/run_${STOP_AT}.log"
mkdir -p "$OUT_DIR"

export HF_HOME="${HF_HOME:-/workspace/hf}"
export STHITI_CACHE="${STHITI_CACHE:-/workspace/sthiti-cache}"
export HF_HUB_OFFLINE=0
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Starting $METHOD ($MODEL) -> $OUT_DIR (stop_at=$STOP_AT / stream_total=$TOTAL)"
echo "Log: $LOG_FILE"

if [ "$METHOD" = "lora" ]; then
  STREAM_ARG=()
  if [ -f "$STREAM_DIR/rows.jsonl" ] && [ -f "$STREAM_DIR/locality.json" ]; then
    STREAM_ARG=(--stream_dir "$STREAM_DIR")
  fi
  python3 "$REPO_DIR/studies/continual/run_lora_stream.py" \
    --model "$MODEL" \
    --out "$OUT_DIR" \
    --n "$TOTAL" \
    --stop_at "$STOP_AT" \
    --per "${BATCH:-50}" \
    --epochs "${EPOCHS:-10}" \
    --bs "${BS:-16}" \
    --lr "${LR:-2e-4}" \
    --replay "$REPLAY" \
    --eval_batch "${EVAL_BATCH:-64}" \
    --eval_every 1000 \
    --general_every 5000 \
    --checkpoint_every 1000 \
    "${STREAM_ARG[@]}" \
    2>&1 | tee -a "$LOG_FILE"
else
  EXTRA_ARGS=()
  if [ "$FAST" = "1" ]; then
    EXTRA_ARGS=(--batch "${BATCH:-50}" --fit_batch "${FIT_BATCH:-32}" --eval_batch "${EVAL_BATCH:-64}" --single_layer)
  fi
  python3 "$REPO_DIR/studies/continual/run_stream.py" \
    --model "$MODEL" \
    --out "$OUT_DIR" \
    --n "$TOTAL" \
    --stop_at "$STOP_AT" \
    --eval_every 1000 \
    --general_every 5000 \
    --checkpoint_every 1000 \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee -a "$LOG_FILE"
fi
