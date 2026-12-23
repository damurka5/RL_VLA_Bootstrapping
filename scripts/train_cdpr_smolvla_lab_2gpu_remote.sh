#!/usr/bin/env bash
# Matched apple-to-plate experiments on the December lab scene.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
export REPO_ROOT ENV_NAME="${ENV_NAME:-cdpr-mjlab}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export WORLDS_PER_RANK="${WORLDS_PER_RANK:-256}"
export SMOLVLA_MICROBATCH_SIZE="${SMOLVLA_MICROBATCH_SIZE:-128}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-2000000}" MAX_UPDATES="${MAX_UPDATES:-0}"
export PPO_EPOCHS="${PPO_EPOCHS:-1}" LR_OVERRIDE="${LR_OVERRIDE:-1e-5}" PRIOR_NOISE_SCALE="${PRIOR_NOISE_SCALE:-1}"
export RLVLA_EMBODIMENT=cdpr RLVLA_SMOLVLA_POLICY_ARCHITECTURE=bounded_residual_v0
export RLVLA_CDPR_FIXED_SCENE_XML="$REPO_ROOT/robots/cdpr/cdpr_mujoco/cdpr_mjwarp_lab_20261218.xml"
export CONFIG="$REPO_ROOT/configs/examples/cdpr_smolvla_three_stage_put_into_latent_correction.yaml"

mode="${MODE:-dropout}"
unset RLVLA_SMOLVLA_THREE_STAGE_STAGE_LOSS_WEIGHTS RLVLA_SMOLVLA_CAMERA_ABLATION_EVAL_ONLY
unset RLVLA_SMOLVLA_LAB_HOLD_LIFT
case "$mode" in
  baseline) dropout=0 ;;
  dropout) dropout="${CAMERA_DROPOUT_PER_VIEW:-0.20}" ;;
  pickup)
    dropout="${CAMERA_DROPOUT_PER_VIEW:-0}"
    export RLVLA_SMOLVLA_THREE_STAGE_STAGE_LOSS_WEIGHTS=0.15,0.70,0.15 ;;
  hold_lift)
    dropout=0
    export RLVLA_SMOLVLA_LAB_HOLD_LIFT=1
    export RLVLA_SMOLVLA_THREE_STAGE_STAGE_LOSS_WEIGHTS=0,0.80,0.20 ;;
  evaluate)
    dropout=0
    export RLVLA_SMOLVLA_CAMERA_ABLATION_EVAL_ONLY=1 ;;
  *) printf 'MODE must be baseline, dropout, pickup, hold_lift, or evaluate.\n' >&2; exit 2 ;;
esac
export RLVLA_SMOLVLA_CAMERA_DROPOUT_PER_VIEW="$dropout"
export RUN_LABEL="${RUN_LABEL:-lab_20261218_$mode}"

export WARMSTART_CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the SmolVLA adapter file or its step directory.}"
if [[ -d "$WARMSTART_CHECKPOINT" ]]; then
  WARMSTART_CHECKPOINT="$WARMSTART_CHECKPOINT/smolvla_grpo_adapter.pt"
fi
[[ -f "$WARMSTART_CHECKPOINT" ]] || { printf 'Checkpoint missing: %s\n' "$WARMSTART_CHECKPOINT" >&2; exit 2; }
unset RESUME_CHECKPOINT LEGACY_INIT_CHECKPOINT RLVLA_SMOLVLA_LEGACY_INIT_CHECKPOINT
unset RLVLA_SMOLVLA_RESET_LOG_STD RLVLA_SMOLVLA_EXPAND_VISION_COLUMNS ANCHOR_BANK ANCHOR_REFERENCE

scene_dir="$REPO_ROOT/runs/three_stage"
scene_count="${SCENE_COUNT:-8192}"
mkdir -p "$scene_dir"
export SCENES="$scene_dir/lab_20261218_apple_plate_${scene_count}.json"
scene_tmp="$(mktemp "$scene_dir/.lab_20261218.XXXXXXXX")"
trap 'rm -f -- "$scene_tmp"' EXIT
conda run --no-capture-output -n "$ENV_NAME" python3 tools/audit/build_cdpr_composition_scenes.py \
  --config "$CONFIG" --count "$scene_count" --seed 20261218 \
  --target-catalogs robocasa_apple --destinations plate \
  --texture-id 1 --gripper-shade 0.94 --output "$scene_tmp"
mv -f -- "$scene_tmp" "$SCENES"
printf 'Lab MJCF: %s\nMode: %s\nCamera dropout per view: %s\n' "$RLVLA_CDPR_FIXED_SCENE_XML" "$mode" "$dropout"
exec bash scripts/train_cdpr_three_stage_sparse_grpo_remote.sh
