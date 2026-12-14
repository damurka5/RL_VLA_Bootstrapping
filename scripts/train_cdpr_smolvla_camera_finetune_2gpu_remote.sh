#!/usr/bin/env bash
# Adapt the 60M SmolVLA checkpoint to the calibrated RGB pair with final-stage GRPO.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"
export REPO_ROOT ENV_NAME="${ENV_NAME:-cdpr-mjlab}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export WORLDS_PER_RANK="${WORLDS_PER_RANK:-256}"
export SMOLVLA_MICROBATCH_SIZE="${SMOLVLA_MICROBATCH_SIZE:-128}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-2000000}" MAX_UPDATES="${MAX_UPDATES:-0}"
export PPO_EPOCHS=1 LR_OVERRIDE=1e-5 PRIOR_NOISE_SCALE=1
export RUN_LABEL="${RUN_LABEL:-camera_finetune_60m_apple_plate}"
export RLVLA_EMBODIMENT=cdpr
export RLVLA_SMOLVLA_POLICY_ARCHITECTURE=bounded_residual_v0
export RLVLA_CDPR_FIXED_SCENE_XML="$REPO_ROOT/robots/cdpr/cdpr_mujoco/cdpr_mjwarp_camera_finetune.xml"
export CONFIG="$REPO_ROOT/configs/examples/cdpr_smolvla_three_stage_put_into_latent_correction.yaml"
export WARMSTART_CHECKPOINT="${CHECKPOINT:-$REPO_ROOT/runs/latent_control_to60m_20261019_224018/rl/step_60025885/smolvla_grpo_adapter.pt}"
if [[ -d "$WARMSTART_CHECKPOINT" ]]; then
  WARMSTART_CHECKPOINT="$WARMSTART_CHECKPOINT/smolvla_grpo_adapter.pt"
fi

unset RESUME_CHECKPOINT LEGACY_INIT_CHECKPOINT RLVLA_SMOLVLA_LEGACY_INIT_CHECKPOINT
unset RLVLA_SMOLVLA_RESET_LOG_STD RLVLA_SMOLVLA_EXPAND_VISION_COLUMNS
unset ANCHOR_BANK ANCHOR_REFERENCE

[[ -f "$WARMSTART_CHECKPOINT" ]] || {
  printf 'Checkpoint missing: %s\nSet CHECKPOINT to the step_60025885 adapter file or directory.\n' "$WARMSTART_CHECKPOINT" >&2
  exit 2
}
printf '%s  %s\n' 'f69360d4a7afeac36b147c6f3a335a7199c9a385f871c568587c85d9d3d86711' "$WARMSTART_CHECKPOINT" |
  sha256sum -c -

scene_dir="$REPO_ROOT/runs/three_stage"
mkdir -p "$scene_dir"
export SCENES="$scene_dir/camera_finetune_20261214_apple_plate_8192.json"
scene_tmp="$(mktemp "$scene_dir/.camera_finetune.XXXXXXXX")"
trap 'rm -f -- "$scene_tmp"' EXIT
conda run --no-capture-output -n "$ENV_NAME" python3 tools/audit/build_cdpr_composition_scenes.py \
  --config "$CONFIG" --count 8192 --seed 20261214 \
  --target-catalogs robocasa_apple --destinations plate \
  --texture-id 1 --gripper-shade 0.94 --output "$scene_tmp"
mv -f -- "$scene_tmp" "$SCENES"
printf 'Calibrated MJCF: %s\n' "$RLVLA_CDPR_FIXED_SCENE_XML"
exec bash scripts/train_cdpr_three_stage_sparse_grpo_remote.sh
