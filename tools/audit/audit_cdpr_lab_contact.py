#!/usr/bin/env python3
"""Measure signed finger/apple contact distances at lab hold-lift resets and during a scripted lift."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path.cwd() if __file__ == "<stdin>" else Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_vla_bootstrapping.policy.mjwarp_rank_local_collector import GroupedFullTaskSceneResetter
from rl_vla_bootstrapping.policy.rank_local_grpo import RankLocalGroupLayout
from rl_vla_bootstrapping.simulation.cdpr_backend import CDPRBackendConfig
from rl_vla_bootstrapping.simulation.cdpr_composition_scenes import read_manifest, select_split

LAB_XML = ROOT / "robots/cdpr/cdpr_mujoco/cdpr_mjwarp_lab_20261218.xml"
GROUP_SIZE = 8


def make_backend(device: str, worlds: int):
    gpu = torch.device(device).type == "cuda"
    config = CDPRBackendConfig(
        backend="mjlab_mjwarp" if gpu else "mujoco_cpu",
        xml_path=LAB_XML, device=device, worlds_per_rank=worlds,
        groups_per_rank=worlds // GROUP_SIZE, grpo_group_size=GROUP_SIZE,
        workspace_z=(0.18, 0.60), action_step_xyz=0.015,
        action_step_yaw=0.08, action_step_gripper=0.05, hold_steps=6,
        nconmax=256,
    )
    if gpu:
        from rl_vla_bootstrapping.simulation.mjlab_mjwarp_backend import MJLabMJWarpCDPRBackend

        return MJLabMJWarpCDPRBackend(config=config, create_renderer=False)

    from rl_vla_bootstrapping.simulation.mujoco_reference_batched_backend import MujocoReferenceBatchedBackend

    return MujocoReferenceBatchedBackend(config=config)


def contact_rows(backend) -> np.ndarray:
    """Return world, geom1, geom2, signed distance in metres."""
    if torch.device(backend.device).type == "cuda":
        count = int(backend._nacon.reshape(-1)[0].item())
        if count > len(backend._contact_worldid):
            raise RuntimeError("The MJWarp contact buffer overflowed during the audit.")
        arrays = (backend._contact_worldid[:count, None], backend._contact_geom[:count],
                  backend._contact_dist[:count, None])
        return torch.cat([array.float() for array in arrays], dim=1).cpu().numpy()

    return np.asarray(
        [(world, contact.geom1, contact.geom2, contact.dist)
         for world, sim in enumerate(backend.sims) for contact in sim.data.contact[:sim.data.ncon]],
        dtype=np.float64,
    ).reshape(-1, 4)


def penetration_mm(backend) -> tuple[np.ndarray, np.ndarray]:
    """Return separate per-world peaks for pads and the rest of the gripper."""
    gpu = torch.device(backend.device).type == "cuda"
    model = backend.host_model if gpu else backend.sims[0].model
    apple = np.flatnonzero(model.geom_bodyid == backend.object_body_ids[0])
    names = [model.geom(i).name for i in range(model.ngeom)]
    pads = [i for i, name in enumerate(names) if name in {"left_finger_pad", "right_finger_pad"}]
    other = [i for i, name in enumerate(names)
             if ("finger" in name or "palm" in name or "gripper" in name) and i not in pads]

    rows = contact_rows(backend)
    rows = rows[(rows[:, 0] >= 0) & (rows[:, 0] < backend.worlds_per_rank)]
    if not np.isfinite(rows[:, 3]).all():
        raise RuntimeError("The collision detector returned a nonfinite contact distance.")
    depths = np.maximum(0.0, -1000.0 * rows[:, 3])
    first, second = rows[:, 1], rows[:, 2]
    world = rows[:, 0].astype(int)
    maxima = []
    for geoms in (pads, other):
        matched = (np.isin(first, apple) & np.isin(second, geoms)) | (
            np.isin(second, apple) & np.isin(first, geoms)
        )
        peak = np.zeros(backend.worlds_per_rank)
        np.maximum.at(peak, world[matched], depths[matched])
        maxima.append(peak)
    return maxima[0], maxima[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worlds < 16 or args.worlds % GROUP_SIZE or args.rounds < 1:
        parser.error("--worlds must be a multiple of eight, at least 16; --rounds must be positive")

    manifest, _ = read_manifest(args.manifest)
    scenes = select_split(manifest, "collection")
    backend = make_backend(args.device, args.worlds)
    try:
        resetter = GroupedFullTaskSceneResetter(
            backend=backend, layout=RankLocalGroupLayout(args.worlds, args.worlds // GROUP_SIZE, GROUP_SIZE),
            scenes=scenes, horizon_decisions=128, base_seed=args.seed, rank=0, hold_lift_starts=True,
        )
        results = {"contact": [], "held": []}
        step = backend.step
        for round_index in range(args.rounds):
            before_settle = None

            def measure_before_settle(actions, active):
                nonlocal before_settle
                if before_settle is None:
                    before_settle = penetration_mm(backend)
                return step(actions, active)

            backend.step = measure_before_settle
            try:
                reset = resetter.reset(update_index=0, round_index=round_index)
            finally:
                backend.step = step
            settled_pad, settled_other = penetration_mm(backend)
            peak_pad, peak_other = settled_pad.copy(), settled_other.copy()
            held = reset.physical_grasp.clone()
            start_z = reset.task_state.initial_target_positions[:, 2]
            peak_lift = torch.zeros_like(start_z)
            commands = torch.zeros((args.worlds, 5), device=backend.device)
            for index in range(24):
                commands[:, 4] = torch.where(~held, -0.50, 0.0) if index < 6 else 0.0
                commands[:, 2] = 0.8 if index >= 6 else 0.0
                state = step(commands, reset.grasp_eligible)
                peak_lift = torch.maximum(peak_lift, state.object_positions[:, 0, 2] - start_z)
                pads, other = penetration_mm(backend)
                np.maximum(peak_pad, pads, out=peak_pad)
                np.maximum(peak_other, other, out=peak_other)

            assert before_settle is not None
            lift = peak_lift.cpu().numpy() * 1000
            # GRPO copies the same starting state to all eight candidates.
            for index in range(0, args.worlds, GROUP_SIZE):
                family = "held" if bool(held[index].item()) else "contact"
                results[family].append(
                    (before_settle[0][index], before_settle[1][index], settled_pad[index],
                     settled_other[index], peak_pad[index], peak_other[index], lift[index])
                )

        fields = (
            "reset_pad_penetration_mm", "reset_other_gripper_penetration_mm",
            "settled_pad_penetration_mm", "settled_other_gripper_penetration_mm",
            "scripted_lift_peak_pad_penetration_mm", "scripted_lift_peak_other_gripper_penetration_mm",
            "scripted_lift_peak_height_mm",
        )
        report = {
            "backend": backend.config.backend, "scene": str(LAB_XML), "manifest": str(args.manifest),
            "worlds": args.worlds, "rounds": args.rounds, "seed": args.seed,
        }
        for family, rows in results.items():
            samples = np.asarray(rows)
            report[family] = {
                "groups": len(rows),
                **{field: {"median": round(float(np.median(column)), 3),
                           "max": round(float(column.max()), 3)}
                   for field, column in zip(fields, samples.T)},
            }
        result = json.dumps(report, indent=2) + "\n"
        print(result, end="")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(result, encoding="utf-8")
    finally:
        backend.close()


if __name__ == "__main__":
    main()
