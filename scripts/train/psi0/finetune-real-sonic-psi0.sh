#!/bin/bash

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <task> [exp]"
    echo "Example: $0 Pick_toys_into_box_and_lift_and_turn_and_put_on_the_chair_new_target_yaw pick-toys"
    echo "Select the action generator with PSI_ACTION_GENERATION=flow|qwen_ar|decoder_ar."
    exit 1
fi

action_generation=${PSI_ACTION_GENERATION:-flow}
psi_home=${PSI_HOME:-/hfm}
data_root=${PSI_SONIC_DATA_ROOT:-$psi_home/data/sonic/lerobot}
vlm_checkpoint=${PSI_VLM_CHECKPOINT:-$psi_home/cache/checkpoints/psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k}

default_batch_size=16
case "$action_generation" in
    flow)
        flow_checkpoint=${PSI_FLOW_ACTION_CHECKPOINT:-$psi_home/cache/checkpoints/psi0/postpre.1by1.pad36.2601131206.ckpt.he30k}
        model_args=(
            --model.no-tune-vlm
            "--model.pretrained-action-header-path=$flow_checkpoint"
            --model.noise-scheduler=flow
            --model.train-diffusion-steps=1000
        )
        ;;
    qwen_ar)
        model_args=(--model.tune-vlm)
        default_batch_size=1
        ;;
    decoder_ar)
        model_args=(--model.no-tune-vlm)
        ;;
    *)
        echo "Invalid PSI_ACTION_GENERATION '$action_generation'. Use flow, qwen_ar, or decoder_ar." >&2
        exit 2
        ;;
esac
train_batch_size=${PSI_SONIC_TRAIN_BATCH_SIZE:-$default_batch_size}

val_args=()
if [ -n "${PSI_SONIC_VAL_REPO:-}" ]; then
    val_args=(--data.val-repo-ids "$PSI_SONIC_VAL_REPO")
fi

export OMP_NUM_THREADS=32
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

source .venv-psi/bin/activate || exit 1

NPROC_PER_NODE=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')
ulimit -n 65535
echo "Training with $NPROC_PER_NODE GPUs"

export task="$1"
task_words=$(echo "$task" | tr '[:upper:]' '[:lower:]' | tr '_' ' ')
default_exp=$(echo "$task_words" | awk '{if (NF>=2) print $1 "-" $2; else print $1}')
if [ "$action_generation" != flow ]; then
    default_exp="$default_exp-$action_generation"
fi
export exp=${2:-$default_exp}

echo "Task: $task"
echo "Experiment name: $exp"
echo "Action generator: $action_generation"

args="
finetune_real_psi0_config \
--seed=292285 \
--train.name=sonic \
--train.data_parallel=ddp \
--train.mixed_precision=bf16 \
--train.train_batch_size=$train_batch_size \
--train.max_checkpoints_to_keep=5 \
--train.gradient_accumulation_steps=1 \
--train.learning_rate=1e-4 \
--train.max_training_steps=40000 \
--train.warmup_ratio=None \
--train.warmup_steps=1000 \
--train.checkpointing_steps=5000 \
--train.validation_steps=1000 \
--train.val_num_batches=20 \
--train.max_grad_norm=1.0 \
--train.lr_scheduler_type=cosine \
--train.lr_scheduler_kwargs.weight_decay=1e-6 \
--train.lr_scheduler_kwargs.betas 0.95 0.999 \
--log.report_to=wandb \
--data.transform.field.stat-path=meta/stats_psi0.json \
--data.transform.field.stat-action-key=action \
--data.transform.field.stat-state-key=states \
--data.transform.field.action_norm_type=bounds \
--data.transform.field.no-use-norm-mask \
--data.transform.field.normalize-state \
--data.transform.model.img-aug \
--data.transform.model.resize.size 240 320 \
--data.transform.model.center_crop.size 240 320 \
--model.action-generation=$action_generation \
--model.n_conditions=0 \
--model.action-chunk-size=30 \
--model.action-dim=78 \
--model.action-exec-horizon=30 \
--model.observation-horizon=1 \
--model.odim=43 \
--model.view_feature_dim=2048 \
--model.no-use_film \
--model.no-combined_temb \
--model.rtc \
--model.max-delay=8
"

# Find an available TCP port starting at 29500 and increment until a free port is found.
find_free_port() {
    start_port=${1:-29500}
    port=${start_port}
    while true; do
        # Use Python socket bind test; binding to 0.0.0.0:port will fail if port is in use.
        CHECK_PORT=${port} python - <<'PY'
import os,sys,socket
port = int(os.environ.get('CHECK_PORT','0'))
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    sock.bind(('0.0.0.0', port))
    sock.close()
    sys.exit(0)
except OSError:
    sys.exit(1)
PY
        if [ $? -eq 0 ]; then
            echo ${port}
            return 0
        fi
        port=$((port+1))
        # avoid infinite loop in pathological cases
        if [ ${port} -gt $((start_port+1000)) ]; then
            echo "Failed to find free port after 1000 attempts" >&2
            return 1
        fi
    done
}

MAIN_PORT=$(find_free_port 29500)
if [ -z "${MAIN_PORT}" ]; then
    echo "Could not find free main process port, aborting." >&2
    exit 1
fi

torchrun --nproc_per_node="$NPROC_PER_NODE" --master_port="$MAIN_PORT" scripts/train.py \
    ${args} "--exp=$exp" "--data.root_dir=$data_root" "--data.train_repo_ids=$task" \
    "--model.model_name_or_path=$vlm_checkpoint" "${model_args[@]}" "${val_args[@]}"

