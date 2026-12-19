# CDPR apple-to-plate transfer, 18 December 2026

## Lab scene

`cdpr_mjwarp_lab_20261218.xml` uses the 640×480 lens models from the camera fine-tuning scene. It changes the overview framing and rolls the view about 3.5° to match the rear edge seen in the recording. The wrist starts with a provisional mount offset of approximately (−7, +95, +101) mm in simulated tool XYZ, looking down about 50°. A plane fit to checker intersections in the first wrist view supplied the initial tilt. The final pose was fitted to the projected apple center and apparent radius across the 15 wrist images, using the existing lens model and an approximate apple position near the final grasp.

The tape indicates roughly 14–15 cm along the external bracket, using surfaces whose positions relative to the yaw axis are uncertain. The fit assumes a 130 mm height difference between the two end-effector references and uses the logged model camera yaw convention. That registration is only used for the offline scene comparison. The fit has a median error of about 13 pixels for the center of the apple at 640×480, with a larger error when the fingers partly cover the apple. The fit needs an independent check against measured lens center, yaw axis and fingertip coordinates.

The 128×128 desk texture uses a rectified 2×2 patch to the right of the apple in `000001_wrist.png`. The individual cells were trimmed and their low-frequency lighting normalized before tiling. The scene also has a dark rear screen, a blue-gray plate, and a taller white housing. The apple mesh was widened toward its collision diameter. The housing and screen have zero contact masks. The desk support, object collision shapes, forces and task success conditions use the existing simulation model.

The quickest calibration follow-up is a still from each robot camera at the same two logged XYZ/yaw poses, one high and one at grasp height. Include the measured square width, the tabletop height, and the lens center relative to the yaw axis and lower jaw tips. A second yaw at the same platform position makes the wrist mount translation easier to distinguish from camera tilt. The raw feeds carry the framing and distortion the policy actually sees.

## Two-A40 runs

Run from the RL_VLA_Bootstrapping checkout on the training server with the existing `cdpr-mjlab` environment and RoboCasa assets. For continuity use the `step_23056563` adapter from `new_cube` or supply another compatible bounded-residual checkpoint explicitly. The simulator warm-start loads the LoRA and residual weights. The LoRA stays frozen and GRPO updates the residual actor. The extra Windows wrist grasp head is outside this simulator policy.

```bash
export CHECKPOINT=/path/to/step_23056563/smolvla_grpo_adapter.pt
MODE=evaluate bash scripts/train_cdpr_smolvla_lab_2gpu_remote.sh
MODE=baseline bash scripts/train_cdpr_smolvla_lab_2gpu_remote.sh
MODE=dropout bash scripts/train_cdpr_smolvla_lab_2gpu_remote.sh
MODE=pickup bash scripts/train_cdpr_smolvla_lab_2gpu_remote.sh
```

- `evaluate` scores the same held-out scenes and random seeds with both cameras, overview only, and wrist only. It writes one row per mode to `validation.jsonl` and exits before optimization. Use it on the initializer and each candidate checkpoint to compare pickup and strict placement on the same scenes.
- `baseline` trains with both cameras and equal loss weights for approach, pickup and placement.
- `dropout` assigns each GRPO group a view for its entire trajectory. The default expected mix is 60% with both views, 20% without wrist, and 20% without overview. All candidates in a group share the mask and at least one camera is visible. `CAMERA_DROPOUT_PER_VIEW` overrides the per-view probability.
- `pickup` assigns 70% of the loss mass to the existing held-lift stage, with 15% for approach and 15% for placement. The pickup milestone requires bilateral held contact and 50 mm lift. Placement still trains release at the goal. The run selects checkpoints using normal two-camera validation.

For a one-update GPU check, use `MAX_UPDATES=1 WORLDS_PER_RANK=64 SMOLVLA_MICROBATCH_SIZE=32` with `MODE=dropout`. To check the local launcher and scene manifest before allocating GPUs, use `DRY_RUN=1`. All runs use the same generator seed and scene split. `launch_provenance.json` records the actual initializer, scene and experiment options. In training logs, `camera_groups/` shows the realized mask mix. In validation compare `validation/three_stage_pickup_rate` and `validation/success_rate` together.
