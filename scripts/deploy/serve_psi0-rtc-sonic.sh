#!/bin/bash

checkpoint_dir=${1:-${CHECKPOINT_DIR:-}}
checkpoint_step=${2:-${CHECKPOINT_STEP:-}}
if [ -z "$checkpoint_dir" ] || [[ ! "$checkpoint_step" =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 <run-dir> <checkpoint-step>" >&2
    echo "You can also set CHECKPOINT_DIR and CHECKPOINT_STEP." >&2
    exit 2
fi

source .venv-psi/bin/activate || exit 1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

exec python src/psi/deploy/psi_serve_rtc_token-sonic.py \
    --host 0.0.0.0 \
    --port 8014 \
    --action_exec_horizon 30 \
    --policy psi \
    --rtc \
    --run-dir="$checkpoint_dir" \
    --ckpt-step="$checkpoint_step"
