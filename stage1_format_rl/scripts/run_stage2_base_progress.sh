#!/usr/bin/env bash
# Stage 2 vLLM launcher for Base progress training.
#   bash run_stage2_base_progress.sh --dry-run   # materialize the five-GPU config
#   bash run_stage2_base_progress.sh --verify    # is_augmented=false assertion (no GPU)
#   bash run_stage2_base_progress.sh --smoke     # one update, no checkpoint
#   bash run_stage2_base_progress.sh --full      # Stage 2 training
set -Eeuo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/_machine.sh"
PROFILE="${TOOLWEAVE_STAGE2_PROFILE:-$STAGE_ROOT/configs/layers/profiles/stage2_vllm_5x48.yaml}"
LOG_DIR="$TOOLWEAVE_LOGS_ROOT"
SMOKE_DIR="$TOOLWEAVE_ARTIFACTS_ROOT/gpu_smoke/stage2_vllm_5x48"
TMP_ROOT="$TOOLWEAVE_SHORT_TEMP_ROOT/stage2-vllm-5x48"
MODEL_PATH="$TOOLWEAVE_ARTIFACTS_ROOT/gate_vs_base/merged/global_step_25"
TRAIN_FILE="$TOOLWEAVE_DATA_ROOT/bfcl_stage1_train_base_100_shuffled_seed42.parquet"
VAL_BASE100="$TOOLWEAVE_DATA_ROOT/checkpoint_gate_eval/val_base_100.parquet"

setup_env() {
    toolweave_activate_conda
    toolweave_apply_topology learner "$PROFILE" --training-config
    CONFIG_DIR="$(dirname -- "$TOOLWEAVE_TRAINING_CONFIG")"
    CONFIG_NAME="$(basename -- "$TOOLWEAVE_TRAINING_CONFIG" .yaml)"
    export TOKENIZERS_PARALLELISM=true
    export NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=0 NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN NCCL_TIMEOUT=3600
    export PYTHONUNBUFFERED=1
    unset PYTORCH_CUDA_ALLOC_CONF
    toolweave_safe_rm_rf "$TMP_ROOT"
    mkdir -p "$TMP_ROOT/ray" "$TMP_ROOT/triton" "$LOG_DIR"
    export TRITON_CACHE_DIR="$TMP_ROOT/triton"
    export RAY_TMPDIR="$TMP_ROOT/ray"
    export TMPDIR="$TMP_ROOT"
}

require_ok() {
    local label="$1" path="$2"
    [[ -e "$path" ]] && echo "  [ok] $label: $path" || { echo "  [FAIL] $label missing: $path"; return 1; }
}

verify_plain_env() {
    echo "== Stage 2 plain-environment assertion =="
    "$TOOLWEAVE_PYTHON" "$STAGE_ROOT/scripts/verify_stage2_plain_env.py" || exit 1
    local fail=0
    require_ok "start model"  "$MODEL_PATH"   || fail=1
    require_ok "train data"   "$TRAIN_FILE"   || fail=1
    require_ok "val base100"  "$VAL_BASE100"  || fail=1
    require_ok "config"       "$TOOLWEAVE_TRAINING_CONFIG" || fail=1
    require_ok "progress reward" "$STAGE_ROOT/rewards/rods_stage2_progress_reward.py" || fail=1
    if (( fail )); then echo "== VERIFY FAILED =="; exit 1; fi
    echo "== VERIFY OK =="
}

run_smoke() {
    setup_env
    verify_plain_env
    local smoke_batch_size="$TOOLWEAVE_LEARNER_WORLD_SIZE"
    echo "== Stage 2 smoke: $smoke_batch_size prompt groups (K=16), no checkpoint =="
    toolweave_safe_rm_rf "$SMOKE_DIR"
    mkdir -p "$SMOKE_DIR"
    ( cd "$AWORLD/EnvTuning" && \
      "$TOOLWEAVE_PYTHON" -m verl.trainer.main_ppo \
        --config-path="$CONFIG_DIR" --config-name="$CONFIG_NAME" \
        "data.train_batch_size=$smoke_batch_size" \
        "actor_rollout_ref.actor.ppo_mini_batch_size=$smoke_batch_size" \
        trainer.total_training_steps=1 \
        trainer.save_freq=-1 \
        trainer.test_freq=-1 \
        trainer.resume_mode=disable \
        trainer.experiment_name=stage2_vllm_smoke \
        trainer.default_local_dir="$SMOKE_DIR/checkpoints" \
        trainer.rollout_data_dir=null \
        trainer.validation_data_dir="$SMOKE_DIR/rollouts" \
    ) 2>&1 | tee "$LOG_DIR/stage2_smoke.log"
    local status=${PIPESTATUS[0]}
    echo "== Stage 2 smoke exit=$status =="
    echo "  verify: 0/1 codes present; score==progress mean; -3/-2/-1 excluded;"
    echo "          group variance & advantage nonzero; backward/KL/grad_norm OK; no ckpt."
    [[ -d "$SMOKE_DIR/checkpoints" ]] && { echo "  [FAIL] smoke wrote checkpoints!"; return 1; }
    return "$status"
}

run_full() {
    setup_env
    verify_plain_env
    echo "== Stage 2 full (base progress, plain env, max 25 updates) =="
    mkdir -p "$TOOLWEAVE_TRAINING_CHECKPOINT_DIR" "$LOG_DIR"
    ( cd "$AWORLD/EnvTuning" && \
      "$TOOLWEAVE_PYTHON" -m verl.trainer.main_ppo \
        --config-path="$CONFIG_DIR" --config-name="$CONFIG_NAME" ) \
      2>&1 | tee "$LOG_DIR/stage2_train.log"
    exit "${PIPESTATUS[0]}"
}

mode="${1:---verify}"
case "$mode" in
    --dry-run)
        toolweave_activate_conda
        "$TOOLWEAVE_PYTHON" -m stage1_format_rl.infrastructure.cli --profile "$PROFILE" preflight
        ;;
    --verify)
        toolweave_activate_conda
        toolweave_apply_topology learner "$PROFILE" --training-config
        verify_plain_env
        ;;
    --smoke)  run_smoke ;;
    --full)   run_full ;;
    *) echo "unknown: $mode"; exit 2 ;;
esac
