from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

from rl_vla_bootstrapping.simulation.cdpr_full_task_outcome import FullTaskOutcome
from rl_vla_bootstrapping.policy.rank_local_grpo import (
    RankLocalGroupLayout,
    torch_group_advantages,
)
from rl_vla_bootstrapping.policy.cdpr_staged_demonstrations import (
    destination_instruction_id,
    object_label,
    release_opening_over_goal,
    student_instruction_text,
)
from rl_vla_bootstrapping.simulation.cdpr_backend import CDPRRenderBatch
from rl_vla_bootstrapping.simulation.cdpr_batched_tasks import (
    ACTIVE_INSTRUCTION_TYPES,
    INSTRUCTION_TO_ID,
    BatchedCatchReleaseDenseReward,
    BatchedMoveToDistanceReward,
    BatchedTaskState,
    BatchedTaskThresholds,
    build_smolvla_state_tensor,
    evaluate_active_sparse_tasks,
    gather_world_slots,
)
from rl_vla_bootstrapping.simulation.cdpr_object_catalog import (
    ACTIVE_EMBODIMENT,
    ACTIVE_CDPR_CATALOGS,
    BOWL_CATALOG,
    CAUGHT_START_GRIP_SQUEEZE,
    CATALOG_TO_ID,
    GRASPABLE_CDPR_CATALOGS,
    INACTIVE_CATALOG_ID,
    OBJECT_VARIANTS,
    PLATE_CATALOG,
    catalog_id,
)


_SHELL_COUNTS = (5, 5, 5, 5, 8, 8, 8, 8, 5)
_SHELL_HORIZON_LOW = (1, 1, 2, 3, 5, 7, 14, 21)
_SHELL_HORIZON_HIGH = (1, 2, 3, 4, 6, 13, 20, 32)
_SHELL_ACTION_LOW = (1, 4, 7, 11, 17, 25, 53, 81)
_SHELL_ACTION_HIGH = (2, 6, 10, 16, 24, 52, 80, 128)
_REST_HEIGHT = tuple(
    OBJECT_VARIANTS[catalog].rest_height for catalog in ACTIVE_CDPR_CATALOGS
)
_FITTED_GRIPPER = tuple(
    OBJECT_VARIANTS[catalog].fitted_gripper_opening
    for catalog in ACTIVE_CDPR_CATALOGS
)
_PLATE_CATALOG_ID = CATALOG_TO_ID[PLATE_CATALOG]
_BOWL_CATALOG_ID = CATALOG_TO_ID[BOWL_CATALOG]
_GRASP_MIN_PAD_FORCE_N = 0.05
_GRASP_PERSISTENCE_STEPS = 2
_GRASP_MAX_RELATIVE_POSITION_SLIP_M = 0.008
_GRASP_MAX_RELATIVE_ORIENTATION_SLIP_RAD = 0.15
_GRASP_MIN_LIFT_M = 0.015
# A GRPO group whose eight candidates score within this of each other carries no
# usable signal, but torch_group_advantages divides by the group std with a
# 1e-6 floor -- so its rollout noise still comes out as full-magnitude
# advantages. On the dense reward the informative-group filter is
# `reward_span > 1e-6`, which never fires (informative_groups has equalled
# groups_collected on every update of every run), so nothing else excludes them.
# Counting them is the cheapest way to see how much of an update is noise.
_DEGENERATE_GROUP_REWARD_STD = 0.05

THREE_STAGE_APPROACH = 0
THREE_STAGE_PICKUP = 1
THREE_STAGE_PLACEMENT = 2
THREE_STAGE_COUNT = 3

CAMERA_VIEWS = ("both", "overview_only", "wrist_only")


def sample_group_camera_views(torch: Any, *, groups: int, probability: float, seed: int) -> Any:
    """Use a separate RNG so camera sampling leaves action noise paired."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draws = torch.rand(groups, generator=generator, device="cpu")
    return (draws < 2 * probability).long() + (draws < probability).long()


def mask_policy_cameras(cameras: CDPRRenderBatch, view_ids: Any) -> CDPRRenderBatch:
    """Keep both camera slots and mask at most one with black RGB."""
    view_ids = view_ids.reshape(-1, 1, 1, 1)
    return CDPRRenderBatch(
        overview=cameras.overview.masked_fill(view_ids == 2, 0),
        wrist=cameras.wrist.masked_fill(view_ids == 1, 0),
    )

# Target-y quartile edges (object world y at the start), identical to
# tools/audit/summarize_kinematic_traces.py DEFAULT_Y_EDGES so training-time
# diagnostics bin the same way as the evaluation tables.
TARGET_Y_QUARTILE_EDGES = (-0.073, 0.002, 0.074)
_LATENT_AXES = ("x", "y", "z", "yaw", "gripper")
# Fixed threshold for the inherited inner tanh of the frozen reference.
_INNER_TANH_SATURATION = 0.9


def gate_episode_offsets(values: Any, holding: Any) -> Any:
    """The effective per-world offset (or its std) for one decision.

    ``values`` is the episode's realized draw, fixed since the reset; worlds
    not yet holding get exactly zero. Evaluated once per decision, before the
    chunk is sampled, so every slot of that chunk carries the same offset.
    """

    return values * holding.unsqueeze(-1).to(dtype=values.dtype)


def latent_slot_records(torch: Any, sample: Mapping[str, Any], action_index: int, likelihood_code: int) -> dict[str, Any]:
    """Records for one executed slot of a latent-likelihood decision.

    Everything comes from the decision that sampled the chunk: the latent
    sample, the clipped command and the effective offset in force when the
    chunk was drawn -- not a later observation or gate. The offset is cloned so
    a later in-place change to the episode offsets cannot reach a stored row.
    """

    executed = sample["executed_action"][:, action_index]
    return {
        "executed_action": executed.detach(),
        "policy_sample": sample["policy_sample"][:, action_index].detach(),
        "behavior_mean_offset": sample["behavior_mean_offset"].detach().clone(),
        "old_log_prob": sample["old_log_prob"][:, action_index].detach(),
        "likelihood_version": torch.full(
            (int(executed.shape[0]),), int(likelihood_code), dtype=torch.int8, device=executed.device
        ),
    }


class LatentRolloutTelemetry:
    """Per-round summaries of the action components and the latent sampler.

    Components are those of the deterministic mean, over live worlds and the
    executed slots of each decision. Clipping and offsets are per executed
    slot of each live world. Quantiles are of the pooled per-slot values.
    """

    def __init__(self, torch: Any, action_dim: int) -> None:
        self.torch = torch
        self.action_dim = int(action_dim)
        self.parts: dict[str, list[Any]] = {
            name: []
            for name in ("reference_logit", "correction", "logit", "mean", "reference_residual")
        }
        self.slots = 0
        self.clipped = None
        self.gated_slots = 0
        self.offset_abs = None

    def record_decision(self, components: Mapping[str, Any], live: Any) -> None:
        for name in self.parts:
            values = components[name][live]
            self.parts[name].append(values.reshape(-1, self.action_dim).detach().float())

    def record_slot(self, sample: Mapping[str, Any], action_index: int, live: Any) -> None:
        torch = self.torch
        latent = sample["policy_sample"][:, action_index][live]
        executed = sample["executed_action"][:, action_index][live]
        offset = sample["behavior_mean_offset"][live]
        clipped = (latent != executed).to(torch.float32).sum(dim=0)
        gated = (offset != 0.0).any(dim=-1)
        offset_abs = offset[gated].abs().sum(dim=0)
        self.clipped = clipped if self.clipped is None else self.clipped + clipped
        self.offset_abs = offset_abs if self.offset_abs is None else self.offset_abs + offset_abs
        self.slots += int(live.sum().item())
        self.gated_slots += int(gated.sum().item())

    def metrics(self) -> dict[str, float]:
        torch = self.torch
        out: dict[str, float] = {}
        axes = _LATENT_AXES[: self.action_dim]
        if self.parts["mean"]:
            pooled = {name: torch.cat(values, dim=0) for name, values in self.parts.items()}
            derived = {
                "reference_logit": pooled["reference_logit"],
                "correction_logit": pooled["correction"],
                "combined_logit": pooled["logit"],
                "mean_action": pooled["mean"],
                "abs_correction": pooled["correction"].abs(),
                "output_tanh_slope": 1.0 - pooled["mean"].pow(2),
            }
            quantiles = torch.tensor([0.05, 0.5, 0.95], dtype=torch.float32, device=pooled["mean"].device)
            for name, values in derived.items():
                q = torch.quantile(values, quantiles, dim=0) if values.shape[0] else None
                for dim, axis in enumerate(axes):
                    out[f"policy_components/{name}_{axis}_mean"] = float(values[:, dim].mean().item())
                    if q is not None:
                        out[f"policy_components/{name}_{axis}_q05"] = float(q[0, dim].item())
                        out[f"policy_components/{name}_{axis}_q50"] = float(q[1, dim].item())
                        out[f"policy_components/{name}_{axis}_q95"] = float(q[2, dim].item())
            saturated = (pooled["reference_residual"].abs() > _INNER_TANH_SATURATION).to(torch.float32)
            for dim, axis in enumerate(axes):
                # Inherited from the frozen reference; it cannot change in a
                # correction run and is reported as a diagnostic only.
                out[f"policy_components/frozen_reference_inner_tanh_saturated_{axis}_fraction"] = float(
                    saturated[:, dim].mean().item()
                )
        if self.slots and self.clipped is not None:
            for dim, axis in enumerate(axes):
                out[f"latent/clip_fraction_{axis}"] = float(self.clipped[dim].item() / self.slots)
            out["latent/offset_gate_occupancy_fraction"] = float(self.gated_slots / self.slots)
            for dim, axis in enumerate(axes):
                out[f"latent/realized_offset_abs_{axis}_mean"] = float(
                    self.offset_abs[dim].item() / max(1, self.gated_slots)
                )
        return out


def target_y_quartile_metrics(
    torch: Any,
    *,
    target_y: Any,
    instruction_ids: Any,
    group_size: int,
    stage_usable: Any,
    record_world: Any,
    record_stage: Any,
    loss_mask: Any,
    advantage: Any,
    plate_id: int,
    bowl_id: int,
) -> dict[str, float]:
    """Informative groups and selected stage records by target-y quartile.

    Pure diagnostics: nothing here feeds the sampler or the loss. Record counts
    are not gradient mass; the |advantage| sums are the unweighted advantage
    mass of the selected rows, also not gradient mass.
    """

    edges = torch.tensor(TARGET_Y_QUARTILE_EDGES, dtype=target_y.dtype, device=target_y.device)
    world_quartile = torch.bucketize(target_y.contiguous(), edges, right=True)
    group_quartile = world_quartile.reshape(-1, int(group_size))[:, 0]
    group_destination = instruction_ids.reshape(-1, int(group_size))[:, 0]
    usable_group = stage_usable.any(dim=0)
    record_quartile = world_quartile.index_select(0, record_world)
    record_destination = instruction_ids.index_select(0, record_world)
    selected = loss_mask.to(dtype=torch.bool)
    out: dict[str, float] = {}
    for q in range(len(TARGET_Y_QUARTILE_EDGES) + 1):
        in_group = group_quartile == q
        out[f"stage_y_quartile/q{q + 1}_usable_groups"] = float((usable_group & in_group).sum().item())
        for destination, did in (("plate", plate_id), ("bowl", bowl_id)):
            out[f"stage_y_quartile/q{q + 1}_{destination}_usable_groups"] = float(
                (usable_group & in_group & (group_destination == did)).sum().item()
            )
        for stage, name in ((THREE_STAGE_APPROACH, "approach"), (THREE_STAGE_PICKUP, "pickup"), (THREE_STAGE_PLACEMENT, "placement")):
            rows = selected & (record_quartile == q) & (record_stage == stage)
            out[f"stage_y_quartile/q{q + 1}_{name}_selected_records"] = float(rows.sum().item())
            out[f"stage_y_quartile/q{q + 1}_{name}_selected_records_abs_advantage"] = float(
                advantage[rows].abs().sum().item()
            )
            for destination, did in (("plate", plate_id), ("bowl", bowl_id)):
                out[f"stage_y_quartile/q{q + 1}_{destination}_{name}_selected_records"] = float(
                    (rows & (record_destination == did)).sum().item()
                )
    return out


def three_stage_group_credit(
    milestone_returns: Any,
    *,
    normalize: bool,
    clip_abs: float,
    dynamic_sampling: bool,
    dynamic_min_pass_rate: float,
    dynamic_max_pass_rate: float,
    min_group_reward_std: float,
    valid: Any | None = None,
) -> tuple[Any, Any]:
    """Compute independent GRPO advantages and masks for three milestones.

    ``milestone_returns`` is ``[stage, group, candidate]`` and contains one
    binary return for each ordered milestone.  Keeping the stage dimension here
    is the essential difference from a cumulative 0/1/2/3 reward: a placement
    failure cannot turn a successful pickup action into a negative example.

    ``valid`` ([group, candidate]) removes candidates from every statistic --
    advantage baseline, pass rate and spread -- and a group needs two valid
    candidates to carry any contrast at all.
    """

    import torch

    if milestone_returns.ndim != 3 or int(milestone_returns.shape[0]) != 3:
        raise ValueError(
            "three-stage returns must have shape [3, groups, candidates], got "
            f"{tuple(milestone_returns.shape)}."
        )
    advantages = torch.stack(
        [
            torch_group_advantages(
                milestone_returns[stage],
                normalize=normalize,
                clip_abs=clip_abs,
                valid=valid,
            )
            for stage in range(THREE_STAGE_COUNT)
        ],
        dim=0,
    )
    returns = milestone_returns.to(dtype=torch.float32)
    if valid is None:
        pass_rate = returns.mean(dim=-1)
        spread = returns.std(dim=-1, unbiased=False)
    else:
        weight = valid.to(dtype=torch.float32).reshape(returns.shape[1:])
        count = weight.sum(dim=-1).clamp_min(1.0)
        pass_rate = (returns * weight).sum(dim=-1) / count
        centered = (returns - pass_rate.unsqueeze(-1)) * weight
        spread = ((centered * centered).sum(dim=-1) / count).sqrt()
    if dynamic_sampling:
        usable = (
            (pass_rate > float(dynamic_min_pass_rate))
            & (pass_rate < float(dynamic_max_pass_rate))
        )
    else:
        usable = torch.ones_like(pass_rate, dtype=torch.bool)
    if float(min_group_reward_std) > 0.0:
        usable &= spread >= float(min_group_reward_std)
    if valid is not None:
        usable &= (valid.reshape(returns.shape[1:]).sum(dim=-1) >= 2).unsqueeze(0)
    return advantages, usable


class NonFiniteEpisodeGuard:
    """End an episode at the step its world was reset for going non-finite.

    The backend contains a diverged world by restoring the calibrated base
    state inside ``step`` -- robot home, objects at their defaults -- and the
    rollout used to keep stepping, scoring and recording that world as if it
    were still the same episode. Its later records then describe a different
    scene under the old episode's credit, and milestones could latch on the
    reset state. This stops the episode at the diverging step: nothing from
    that step on is scored, and the caller excludes the whole episode from
    learning while its pre-divergence milestones still count in the reported
    rates (a diverged episode is a failure, not a missing row).

    Every world is physics-stepped, finished or not, so the backend's events
    include worlds whose episode had already ended. Those are ``idle`` and
    harmless: their records were complete and the reset never reached them.
    """

    def __init__(self, backend: Any, torch: Any, worlds: int, device: Any) -> None:
        self._torch = torch
        self._device = device
        self._backend = backend
        self._peek = getattr(backend, "nonfinite_world_mask", None)
        # Anything still pending belongs to an earlier rollout (validation did
        # not pop before this fix); clear it so it cannot be charged here.
        pop = getattr(backend, "pop_nonfinite_world_events", None)
        self.stale_events = 0 if pop is None else int(pop())
        self.seen = torch.zeros((int(worlds),), dtype=torch.bool, device=device)
        self.live = torch.zeros_like(self.seen)
        self.idle = torch.zeros_like(self.seen)

    @property
    def enabled(self) -> bool:
        return self._peek is not None

    def after_step(self, step_active: Any) -> Any:
        """Record this step's divergences; return ``step_active`` without them."""

        if self._peek is None:
            return step_active
        seen = self._torch.as_tensor(
            self._peek(), dtype=self._torch.bool, device=self._device
        ).reshape(-1)
        newly = seen & ~self.seen
        self.seen |= newly
        live = newly & step_active
        self.live |= live
        self.idle |= newly & ~step_active
        return step_active & ~live

    def finish(self) -> int:
        """Pop the backend's event count (plus any stale events) and clear it."""

        pop = getattr(self._backend, "pop_nonfinite_world_events", None)
        return self.stale_events + (0 if pop is None else int(pop()))


def stage_balanced_record_weights(
    credit_stage: Any, valid_mask: Any, *, stage_count: int = THREE_STAGE_COUNT
) -> Any:
    """Give every represented stage equal total loss mass.

    Long approach/carry segments otherwise dominate solely because they emit
    more transitions.  The returned weights average to one over valid rows, so
    enabling the split does not silently change the optimizer's overall scale.
    """

    import torch

    stage = credit_stage.to(dtype=torch.int64).reshape(-1)
    valid = valid_mask.to(dtype=torch.bool).reshape(-1)
    if int(stage.numel()) != int(valid.numel()):
        raise ValueError("credit_stage and valid_mask lengths differ.")
    weights = torch.zeros_like(stage, dtype=torch.float32)
    represented = []
    for value in range(int(stage_count)):
        selected = valid & (stage == value)
        if bool(selected.any().item()):
            represented.append(selected)
    if not represented:
        return weights
    total = valid.sum().to(dtype=torch.float32)
    per_stage = total / float(len(represented))
    for selected in represented:
        weights[selected] = per_stage / selected.sum().to(dtype=torch.float32)
    return weights


@dataclass(frozen=True)
class ThreeStageMilestones:
    approached: Any
    picked_up: Any
    placed: Any
    released: Any
    carry_slip: Any
    wrong_place: Any
    outcome: Any = None
    diagnostics: Any = None
    held_lift_steps: Any = None

    @classmethod
    def zeros(cls, torch: Any, worlds: int, device: Any) -> "ThreeStageMilestones":
        empty = torch.zeros((worlds,), dtype=torch.bool, device=device)
        return cls(*(empty.clone() for _ in range(6)))


def advance_three_stage_milestones(
    state: ThreeStageMilestones,
    *,
    reset: Any,
    low_dim: Any,
    result: Any,
    physical_grasp: Any,
    gripper_command: Any,
    previous_opening: Any,
    active_mask: Any,
    approach_distance_m: float = 0.03,
    approach_min_opening: float = 0.90,
    approach_max_object_displacement_m: float = 0.01,
    lift_height_m: float = 0.05,
    lift_hold_steps: int = 1,
) -> ThreeStageMilestones:
    """Advance ordered, one-way task milestones from production diagnostics."""

    import torch

    target = gather_world_slots(
        low_dim.object_positions, reset.task_state.target_slots
    )
    receptacle = gather_world_slots(
        low_dim.object_positions, reset.task_state.reference_slots
    )
    displacement = torch.linalg.vector_norm(
        target - reset.task_state.initial_target_positions, dim=-1
    )
    near = result.diagnostics["pick_grasp_distance"] <= float(approach_distance_m)
    open_hand = low_dim.gripper_opening >= float(approach_min_opening)
    unmoved = displacement <= float(approach_max_object_displacement_m)
    grasped_now = physical_grasp & result.diagnostics["grasped"].to(dtype=torch.bool)
    # Reward observable progress, even when the student closes before reaching
    # the old open-hand gate. A real persistent grasp proves approach occurred.
    approached = state.approached | (active_mask & (near | grasped_now))
    held_lift = grasped_now & (result.diagnostics["target_lift"] >= float(lift_height_m))
    held_lift_steps = state.held_lift_steps
    pickup_now = held_lift
    if lift_hold_steps > 1:
        if held_lift_steps is None:
            held_lift_steps = torch.zeros_like(active_mask, dtype=torch.int64)
        held_lift_steps = torch.where(
            active_mask & held_lift, held_lift_steps + 1, 0
        )
        pickup_now = held_lift_steps >= lift_hold_steps
    picked_up = state.picked_up | (active_mask & pickup_now)
    release_in_progress = release_opening_over_goal(
        command=gripper_command,
        opening=low_dim.gripper_opening,
        previous_opening=previous_opening,
        target_xy=target[:, :2],
        receptacle_xy=receptacle[:, :2],
        radius=result.diagnostics["container_xy_radius"],
    )
    outcome = state.outcome
    if outcome is None:
        outcome = FullTaskOutcome.zeros(torch, int(active_mask.numel()), active_mask.device)
    outcome = outcome.advance(
        active=active_mask, native_success=result.success.to(dtype=torch.bool),
        physical_grasp=physical_grasp, held_lift=result.diagnostics["pick_success"],
        released=result.diagnostics["released"].to(dtype=torch.bool),
        release_in_progress=release_in_progress,
        wrong_place=result.diagnostics["wrong_place_drop"].to(dtype=torch.bool),
    )
    diagnostics = dict(state.diagnostics or {})
    events = {
        "raw_reach": near, "open_hand": open_hand, "unmoved": unmoved,
        "open_hand_reach": near & open_hand,
        "legacy_approach": near & open_hand & unmoved,
        "reach_closed_hand": near & ~open_hand,
        "reach_displaced_object": near & ~unmoved,
        "approach_recovered_by_grasp": grasped_now & ~state.approached & ~near,
        "physical_grasp": physical_grasp,
        "physical_held_lift": held_lift,
        "non_finite_ee": ~torch.isfinite(low_dim.ee_position).all(dim=-1),
    }
    if lift_hold_steps > 1:
        events["sustained_held_lift"] = pickup_now
    for name, event in events.items():
        diagnostics[name] = diagnostics.get(name, torch.zeros_like(active_mask)) | (active_mask & event)
    # Diagnostic counterfactual only. It never gates the actual task outcome.
    legacy = diagnostics["legacy_approach"]
    diagnostics["lift_without_legacy_approach"] = (
        diagnostics.get("lift_without_legacy_approach", torch.zeros_like(active_mask))
        | (active_mask & held_lift & ~legacy)
    )
    # The unconditional wrong-place rule, latched whether or not it terminates
    # this run. Under it the episode would have ended at the first firing, so
    # `strict_under_legacy_termination` is the verdict the old protocol gives.
    legacy_wrong = active_mask & result.diagnostics.get(
        "wrong_place_drop_legacy", result.diagnostics["wrong_place_drop"]
    ).to(dtype=torch.bool)
    zeros = torch.zeros_like(active_mask)
    diagnostics["wrong_place_legacy"] = diagnostics.get("wrong_place_legacy", zeros) | legacy_wrong
    diagnostics["wrong_place_legacy_without_lift"] = (
        diagnostics.get("wrong_place_legacy_without_lift", zeros) | (legacy_wrong & ~outcome.lifted)
    )
    diagnostics["wrong_place_legacy_after_lift"] = (
        diagnostics.get("wrong_place_legacy_after_lift", zeros) | (legacy_wrong & outcome.lifted)
    )
    diagnostics["strict_under_legacy_termination"] = (
        outcome.strict & ~diagnostics["wrong_place_legacy"]
    )
    diagnostics["native"] = outcome.native
    diagnostics["strict"] = outcome.strict
    diagnostics["strict_without_legacy_approach"] = outcome.strict & ~legacy
    # The standard task uses strict success to recover a missed pickup
    # milestone. Hold/lift training requires the measured dwell explicitly.
    diagnostics["strict_without_pickup_milestone"] = (
        diagnostics.get("strict_without_pickup_milestone", torch.zeros_like(active_mask))
        | (outcome.strict & ~picked_up)
    )
    if lift_hold_steps == 1:
        picked_up = picked_up | outcome.strict
    approached = approached | picked_up
    return ThreeStageMilestones(
        approached=approached, picked_up=picked_up, placed=outcome.strict,
        released=outcome.released, carry_slip=outcome.carry_slip,
        wrong_place=outcome.wrong_place, outcome=outcome, diagnostics=diagnostics,
        held_lift_steps=held_lift_steps,
    )


def add_full_task_bonus(
    *,
    advantage: Any,
    usable: Any,
    record_stage: Any,
    record_world: Any,
    full_task_advantage: Any,
    full_task_usable: Any,
    bonus: float,
    achieved: Any | None = None,
    achieved_negative_scale: float = 1.0,
) -> tuple[Any, Any, Any]:
    """Credit approach and pickup actions with the full-instruction outcome.

    The +1 for completing the whole instruction is a fourth binary return,
    strict success, group-normalized like the stage streams. Adding it to the
    placement reward would change nothing: the placement stream already IS
    strict success, and per-group normalization cancels its scale. What the
    staged credit lacks is the reverse link. An approach or pickup action is
    judged only by its own milestone, so a lift that is later dropped earns
    the same credit as one that is carried home. This adds
    ``bonus * A_full(candidate)`` to every approach and pickup row. Placement
    rows are left alone: they already carry exactly that advantage, and
    doubling it would re-weight the stages toward placement.

    A row whose own stage group has no contrast (e.g. every candidate
    approached) becomes usable when the full-task group has contrast, carrying
    only the bonus term. Returns the new advantages, usability and the mask of
    rows that received a bonus.

    ``achieved`` marks rows whose candidate reached that row's OWN milestone.
    On those rows a negative full-task advantage is multiplied by
    ``achieved_negative_scale``; 1.0 leaves the bonus symmetric. Below 1, a
    grasp that was later dropped is no longer pushed down for the drop. The
    placement rows, where the carry and release actions live, still carry the
    full signed outcome. The trade was measured in the 30M-57M run: grasp
    fell from 82.8% to 69.6%, and approach recovered by a late grasp fell
    from 36.9% to 14.3%. A completed chain's approach and pickup still
    out-credit a dropped one, so the preference for good grasps survives.
    """

    import torch

    stage_part = torch.where(usable, advantage, torch.zeros_like(advantage))
    bonus_rows = (
        (record_stage != THREE_STAGE_PLACEMENT)
        & full_task_usable.index_select(0, record_world)
    )
    full = full_task_advantage.index_select(0, record_world).to(advantage.dtype)
    if achieved is not None and float(achieved_negative_scale) != 1.0:
        full = torch.where(
            achieved & (full < 0), full * float(achieved_negative_scale), full
        )
    bonus_part = torch.where(
        bonus_rows, float(bonus) * full, torch.zeros_like(advantage)
    )
    return stage_part + bonus_part, usable | bonus_rows, bonus_rows


def three_stage_count_metrics(state: ThreeStageMilestones, instruction_ids: Any,
                              *, prefix: str = "three_stage/") -> dict[str, float]:
    """Counters with explicit denominators, safe to sum over rounds and ranks."""
    import torch
    events = dict(state.diagnostics or {})
    events.update(approach=state.approached, pickup=state.picked_up,
                  placement=state.placed, carry_slip=state.carry_slip,
                  wrong_place=state.wrong_place)
    metrics = {}
    for destination, selected in (
        ("", torch.ones_like(instruction_ids, dtype=torch.bool)),
        ("plate_", instruction_ids == INSTRUCTION_TO_ID["put_into_plate"]),
        ("bowl_", instruction_ids == INSTRUCTION_TO_ID["put_into_bowl"]),
    ):
        metrics[f"{prefix}{destination}episodes"] = float(selected.sum().item())
        for name, event in events.items():
            metrics[f"{prefix}{destination}{name}_count"] = float((event & selected).sum().item())
    return metrics


def add_three_stage_rates(metrics: dict[str, float], *, prefix: str = "three_stage/") -> None:
    for destination in ("", "plate_", "bowl_"):
        denominator = max(1.0, metrics.get(f"{prefix}{destination}episodes", 0.0))
        start = f"{prefix}{destination}"
        for key, value in list(metrics.items()):
            if not key.startswith(start) or not key.endswith("_count"):
                continue
            name = key[len(start):-len("_count")]
            if not destination and name.startswith(("plate_", "bowl_")):
                continue
            metrics[f"{start}{name}_rate"] = value / denominator


def sample_active_priors(runtime, cameras, states, instructions, indices, vision_dim, microbatch):
    """Run VLA only on live worlds, scatter priors/features to collector shape.

    This changes stochastic sampling order; it is opt-in and is not a claim of
    bitwise equivalence to full-world inference. Both arms of the pilot use it.
    """
    kwargs = dict(primary_images=cameras.overview[indices], wrist_images=cameras.wrist[indices],
                  states=states[indices], instructions=tuple(instructions[i] for i in indices.tolist()),
                  microbatch_size=microbatch)
    if vision_dim:
        prior, features = runtime.sample_cdpr_chunks_and_vision_from_tensors(**kwargs, vision_dim=vision_dim)
        full_features = features.new_zeros((states.shape[0], features.shape[1]))
        full_features.index_copy_(0, indices, features)
    else:
        prior = runtime.sample_cdpr_chunks_from_tensors(**kwargs)
        full_features = None
    full_prior = prior.new_zeros((states.shape[0], *prior.shape[1:]))
    full_prior.index_copy_(0, indices, prior)
    return full_prior, full_features


def vla_capture_world_indices(horizons: Any, group_size: int, max_records: int) -> Any:
    """Select whole active groups for decision-zero LoRA capture.

    The handoff probe leaves rejected/unplanned groups at horizon zero. Taking
    worlds 0..127 captured only inactive worlds in its first successful run.
    With every world active this preserves the previous index order and cap.
    """
    import torch

    if group_size < 2 or horizons.ndim != 1 or horizons.numel() % group_size:
        raise ValueError('LoRA capture requires complete scene groups')
    live = (horizons > 0).reshape(-1, group_size)
    if bool((live.any(dim=1) != live.all(dim=1)).any()):
        raise ValueError('LoRA capture group mixes active and inactive candidates')
    groups = torch.nonzero(live.all(dim=1), as_tuple=False).reshape(-1)
    if max_records <= 0:
        return torch.empty(0, dtype=torch.long, device=horizons.device)
    groups = groups[:max(1, max_records // group_size)]
    return (groups[:, None] * group_size
            + torch.arange(group_size, device=horizons.device)[None, :]).reshape(-1)


def _post_grasp_action_z_metrics(
    action_z_sum: Any,
    action_steps: Any,
) -> dict[str, float]:
    """Mean and per-episode spread of the post-grasp z command.

    A lift needs the mean ``a_z`` held above the loaded plant's dead zone for
    roughly thirteen consecutive env steps. ``..._mean`` says whether the policy
    commands that; ``..._episode_std`` is the spread of the per-episode means,
    i.e. how far exploration actually reaches along sustained bias. With i.i.d.
    per-step noise that spread is sigma/sqrt(N) and shrinks as episodes get
    longer, which is the opposite of what a dead-zoned axis needs.
    """

    import torch

    grasped = action_steps > 0.0
    count = int(grasped.sum().item())
    if count == 0:
        return {
            "post_grasp_action_z_mean": 0.0,
            "post_grasp_action_z_episode_std": 0.0,
            "post_grasp_action_z_episodes": 0.0,
        }
    per_episode = action_z_sum[grasped] / action_steps[grasped]
    return {
        "post_grasp_action_z_mean": float(
            (action_z_sum.sum() / action_steps.sum().clamp_min(1.0)).item()
        ),
        "post_grasp_action_z_episode_std": float(
            per_episode.std(unbiased=False).item() if count > 1 else 0.0
        ),
        "post_grasp_action_z_episodes": float(count),
    }


def post_grasp_metrics(
    first_grasp_step: Any,
    ee_z_at_first_grasp: Any,
    peak_ee_z_after_grasp: Any,
    prelifted: Any | None = None,
) -> dict[str, float]:
    """Summarize what each world did AFTER it first held a real grasp.

    ``physical_grasp_rate`` and ``physical_lift_rate`` report that two thirds of
    grasps never become lifts; they cannot say why. These three numbers separate
    the candidates:

    * ``post_grasp_first_env_step_mean`` near the horizon -- the grasp lands too
      late for a lift to fit in the remaining steps.
    * ``post_grasp_rise_mean_m`` near zero -- the policy holds the object and
      never commands upward.
    * a healthy rise with a low lift rate -- it lifts and then settles, and since
      the GRPO return is the last active step's reward that scores as no lift.

    Worlds that never grasped are excluded rather than counted as zero, which
    would make the means track the grasp rate instead of the behaviour. Both
    means are 0.0 when nothing grasped; ``post_grasp_worlds`` makes that visible
    instead of it reading as a real measurement.

    ``prelifted`` marks the worlds that were RESET already holding the object.
    They are split into their own ``*_prelifted`` keys rather than folded in or
    dropped. Folding them in would corrupt both numbers -- they grasp at env step
    0 by construction, so a rising pre-grasped fraction alone would drag
    ``post_grasp_first_env_step_mean`` toward 0 and it would stop meaning "how
    late the policy earns its grasp", which is the comparison these metrics
    exist to support across runs. Dropping them would throw away the one
    measurement the pre-grasped stage is there to produce: whether the policy
    raises an object it is handed.
    """

    import torch

    grasped = first_grasp_step >= 0
    if prelifted is None:
        prelifted = torch.zeros_like(grasped)
    zeros = torch.zeros_like(peak_ee_z_after_grasp)
    rise = peak_ee_z_after_grasp - ee_z_at_first_grasp
    steps = first_grasp_step.to(dtype=peak_ee_z_after_grasp.dtype)

    def summarize(selected: Any, suffix: str) -> dict[str, float]:
        count = float(selected.sum().item())
        denominator = max(count, 1.0)
        step_sum = torch.where(selected, steps, zeros).sum()
        rise_sum = torch.where(selected, rise, zeros).sum()
        return {
            f"post_grasp_first_env_step_mean{suffix}": float(
                step_sum.item() / denominator
            ),
            f"post_grasp_rise_mean_m{suffix}": float(
                rise_sum.item() / denominator
            ),
            f"post_grasp_worlds{suffix}": count,
        }

    return {
        **summarize(grasped & ~prelifted, ""),
        **summarize(grasped & prelifted, "_prelifted"),
    }


def _release_clearance_metrics(task_state: Any) -> dict[str, float]:
    """Mean and count of the latched release clearance, over releases only.

    Reported so ``put_release_max_height`` can be set from a measurement rather
    than a guess. The gate is off until it is, because the threshold has to sit
    ABOVE the object's own resting clearance inside the receptacle -- an object
    at rest already has a positive clearance, and a threshold below it denies
    every placement including correct ones.
    """

    import torch

    clearance = getattr(task_state, "release_clearance", None)
    if clearance is None:
        return {
            "release_clearance_mean_m": 0.0,
            "release_clearance_worlds": 0.0,
        }
    released = torch.isfinite(clearance)
    count = float(released.sum().item())
    if count <= 0.0:
        return {
            "release_clearance_mean_m": 0.0,
            "release_clearance_worlds": 0.0,
        }
    return {
        "release_clearance_mean_m": float(
            clearance[released].mean().item()
        ),
        "release_clearance_worlds": count,
    }


def instruction_outcome_counts(
    successes: Any,
    task_ids: Any,
    instruction_ids: Mapping[str, int],
    prelifted_groups: Any | None = None,
    ever_grasped: Any | None = None,
    caught_groups: Any | None = None,
) -> dict[str, float]:
    """Per-instruction success/world counts, whole-run and approach-only.

    Two pairs per instruction. ``instruction_successes/{name}`` counts every
    world and is the run's outcome. ``instruction_successes_normal_start/{name}``
    counts only the groups that actually performed an approach, and is what the
    approach curriculum's pass-rate gate must be measured on: a pre-grasped
    pick_up start begins with the object already in the gripper, so it says
    nothing about whether the policy can reach an object from the current start
    distance -- while succeeding far more often (0.32 against 0.12 measured),
    which would promote the start-distance cap on the strength of episodes that
    skip the approach entirely.

    A THIRD pair when ``caught_groups`` is supplied:
    ``instruction_successes_uncaught_start/{name}`` counts only the groups that
    did NOT begin with the object between the fingers -- the composed
    grasp-carry-release rather than the caught carry.

    The normal-start pair cannot substitute, and this is the same class of
    error as gating on a pre-grasped pick_up. A caught placement episode DOES
    perform an approach, so it is inside `normal_start` by construction, and
    while the caught-fraction curriculum is annealing the pair reports a BLEND
    whose mixture is the knob's value. Measured on phase 7 at caught fraction
    0.8: the blended gate read 0.42 for put_into_plate while the composed
    validation of the same policy read 0.013, so the cap promoted four times on
    a number that mostly described the carry-only task the run had already
    learned.

    Plain counts, so the update-boundary all-reduce turns them into global sums
    and every rank derives the same rate without an extra collective.
    """

    import torch

    counts: dict[str, float] = {}
    candidates = int(successes.shape[1])
    prelifted = (
        None if prelifted_groups is None
        else prelifted_groups.to(dtype=torch.bool)
    )
    caught = (
        None if caught_groups is None else caught_groups.to(dtype=torch.bool)
    )
    for name, instruction_id in instruction_ids.items():
        selected = task_ids == int(instruction_id)
        approach = selected if prelifted is None else selected & ~prelifted
        counts[f"instruction_successes/{name}"] = float(
            successes[selected].sum().item()
        )
        counts[f"instruction_worlds/{name}"] = float(
            selected.sum().item() * candidates
        )
        counts[f"instruction_successes_normal_start/{name}"] = float(
            successes[approach].sum().item()
        )
        counts[f"instruction_worlds_normal_start/{name}"] = float(
            approach.sum().item() * candidates
        )
        if ever_grasped is not None:
            counts[f"instruction_grasps_normal_start/{name}"] = float(
                ever_grasped[approach].sum().item()
            )
        if caught is not None:
            uncaught = approach & ~caught
            counts[f"instruction_successes_uncaught_start/{name}"] = float(
                successes[uncaught].sum().item()
            )
            counts[f"instruction_worlds_uncaught_start/{name}"] = float(
                uncaught.sum().item() * candidates
            )
    return counts


def resolve_mjwarp_instruction_ids(
    instruction_types: Sequence[str] | None,
) -> tuple[int, ...]:
    names = tuple(instruction_types or ACTIVE_INSTRUCTION_TYPES)
    if not names:
        raise ValueError("At least one MJWarp instruction type is required.")
    resolved: list[int] = []
    seen: set[int] = set()
    for raw_name in names:
        name = str(raw_name).strip().lower().replace("-", "_")
        if name not in INSTRUCTION_TO_ID:
            raise ValueError(
                f"Unsupported MJWarp instruction type {raw_name!r}; supported "
                f"values are {', '.join(ACTIVE_INSTRUCTION_TYPES)}."
            )
        task_id = int(INSTRUCTION_TO_ID[name])
        if task_id not in seen:
            seen.add(task_id)
            resolved.append(task_id)
    return tuple(resolved)


def resolve_mjwarp_catalog_ids(
    allowed_objects: Sequence[str] | None,
) -> tuple[int, ...]:
    names = tuple(allowed_objects or ACTIVE_CDPR_CATALOGS)
    if not names:
        raise ValueError("At least one MJWarp object catalog is required.")
    resolved: list[int] = []
    seen: set[int] = set()
    for name in names:
        object_id = int(catalog_id(name))
        if object_id not in seen:
            seen.add(object_id)
            resolved.append(object_id)
    return tuple(resolved)


def _quaternion_multiply(left: Any, right: Any) -> Any:
    """Hamilton product for batched MuJoCo wxyz quaternions."""

    import torch

    lw, lx, ly, lz = left.unbind(dim=-1)
    rw, rx, ry, rz = right.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def _relative_quaternion(parent: Any, child: Any) -> Any:
    conjugate = parent.clone()
    conjugate[..., 1:] *= -1.0
    result = _quaternion_multiply(conjugate, child)
    return result / result.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)


def _cosine_2d(vector: Any, reference: Any) -> Any:
    """Per-row cosine between two 2-D vectors; 0 when either is ~zero."""

    numerator = (vector * reference).sum(dim=-1)
    denominator = (
        vector.norm(dim=-1).clamp_min(1.0e-8)
        * reference.norm(dim=-1).clamp_min(1.0e-8)
    )
    return numerator / denominator


@dataclass
class RankLocalCurriculum:
    device: Any
    promotion_success: float = 0.80
    demotion_success: float = -1.0
    validation_rollouts_per_shell: int = 50
    min_updates: int = 1
    saturation_abort_threshold: float = 1.01
    current_shell: Any | None = None
    updates: int = 0

    def __post_init__(self) -> None:
        import torch

        if self.current_shell is None:
            self.current_shell = torch.zeros(
                (len(ACTIVE_INSTRUCTION_TYPES),),
                dtype=torch.int64,
                device=self.device,
            )
        else:
            self.current_shell = torch.as_tensor(
                self.current_shell, dtype=torch.int64, device=self.device
            ).reshape(len(ACTIVE_INSTRUCTION_TYPES))
        self._shell_max = torch.tensor(
            [count - 1 for count in _SHELL_COUNTS],
            dtype=torch.int64,
            device=self.device,
        )
        count = len(ACTIVE_INSTRUCTION_TYPES)
        self.train_updates = torch.zeros(
            (count,), dtype=torch.int64, device=self.device
        )
        self.last_promoted_update = torch.zeros_like(self.train_updates)
        self.pending_success_sum = torch.zeros(
            (count,), dtype=torch.float32, device=self.device
        )
        self.pending_rollouts = torch.zeros(
            (count,), dtype=torch.int64, device=self.device
        )
        self.validation_success = torch.zeros_like(self.pending_success_sum)
        self.validation_rollouts = torch.zeros_like(self.pending_rollouts)
        self.action_saturation = torch.zeros_like(self.pending_success_sum)

    def update_once_per_optimizer_update(
        self,
        *,
        group_instruction_ids: Any,
        group_shell_ids: Any,
        candidate_success: Any,
    ) -> dict[str, float]:
        """Aggregate curriculum evidence once, then broadcast rank-0 state."""

        import torch
        import torch.distributed as dist

        task_ids = group_instruction_ids.to(dtype=torch.int64).reshape(-1)
        shell_ids = group_shell_ids.to(dtype=torch.int64).reshape(-1)
        outcomes = candidate_success.to(dtype=torch.float32)
        if outcomes.ndim != 2:
            raise ValueError(
                "candidate_success must have shape [groups, candidates]."
            )
        candidates_per_group = int(outcomes.shape[1])
        group_successes = outcomes.sum(dim=1)
        sums = torch.zeros(
            (len(ACTIVE_INSTRUCTION_TYPES),),
            dtype=torch.float32,
            device=self.device,
        )
        counts = torch.zeros(
            sums.shape, dtype=torch.int64, device=self.device
        )
        train_presence = torch.zeros_like(counts)
        frontier = self.current_shell.index_select(0, task_ids)
        frontier_sample = shell_ids == frontier
        sums.scatter_add_(
            0,
            task_ids,
            group_successes
            * frontier_sample.to(dtype=group_successes.dtype),
        )
        counts.scatter_add_(
            0,
            task_ids,
            frontier_sample.to(dtype=torch.int64) * candidates_per_group,
        )
        train_presence.scatter_add_(
            0, task_ids, frontier_sample.to(dtype=torch.int64)
        )
        packed = torch.cat(
            (
                sums,
                counts.to(dtype=torch.float32),
                train_presence.to(dtype=torch.float32),
            ),
            dim=0,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        sums, count_values, presence_values = packed.chunk(3)
        counts = count_values.to(dtype=torch.int64)
        train_presence = presence_values.to(dtype=torch.int64)
        self.pending_success_sum.add_(sums)
        self.pending_rollouts.add_(counts)
        self.train_updates.add_((train_presence > 0).to(dtype=torch.int64))
        self.updates += 1
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if rank == 0:
            required_rollouts = max(
                1, int(self.validation_rollouts_per_shell)
            )
            for instruction_index in range(len(ACTIVE_INSTRUCTION_TYPES)):
                rollouts = int(
                    self.pending_rollouts[instruction_index].item()
                )
                if rollouts < required_rollouts:
                    continue
                success_rate = float(
                    (
                        self.pending_success_sum[instruction_index]
                        / max(1, rollouts)
                    ).item()
                )
                self.validation_success[instruction_index] = success_rate
                self.validation_rollouts[instruction_index] = rollouts
                self.pending_success_sum[instruction_index] = 0.0
                self.pending_rollouts[instruction_index] = 0

                shell = int(self.current_shell[instruction_index].item())
                if (
                    success_rate <= float(self.demotion_success)
                    and shell > 0
                ):
                    self.current_shell[instruction_index] = shell - 1
                    continue
                can_validate = (
                    int(self.train_updates[instruction_index].item())
                    - int(self.last_promoted_update[instruction_index].item())
                    >= max(1, int(self.min_updates))
                )
                saturation_ok = (
                    float(self.action_saturation[instruction_index].item())
                    < float(self.saturation_abort_threshold)
                )
                if (
                    can_validate
                    and saturation_ok
                    and success_rate >= float(self.promotion_success)
                    and shell < int(self._shell_max[instruction_index].item())
                ):
                    self.current_shell[instruction_index] = shell + 1
                    self.last_promoted_update[instruction_index] = (
                        self.train_updates[instruction_index]
                    )
        if dist.is_available() and dist.is_initialized():
            canonical_tensors = (
                self.current_shell,
                self.train_updates,
                self.last_promoted_update,
                self.pending_success_sum,
                self.pending_rollouts,
                self.validation_success,
                self.validation_rollouts,
                self.action_saturation,
            )
            canonical = torch.cat(
                [
                    tensor.to(dtype=torch.float64).reshape(-1)
                    for tensor in canonical_tensors
                ],
                dim=0,
            )
            dist.broadcast(canonical, src=0)
            offset = 0
            for tensor in canonical_tensors:
                size = int(tensor.numel())
                tensor.copy_(
                    canonical[offset : offset + size]
                    .reshape(tensor.shape)
                    .to(dtype=tensor.dtype)
                )
                offset += size
        output: dict[str, float] = {}
        for index, name in enumerate(ACTIVE_INSTRUCTION_TYPES):
            pending_rate = float(
                (
                    self.pending_success_sum[index]
                    / self.pending_rollouts[index].clamp_min(1)
                ).item()
            )
            output[f"curriculum/{name}/success_rate"] = float(
                self.validation_success[index].item()
            )
            output[f"curriculum/{name}/rollouts"] = float(
                self.validation_rollouts[index].item()
            )
            output[f"curriculum/{name}/pending_success_rate"] = pending_rate
            output[f"curriculum/{name}/pending_rollouts"] = float(
                self.pending_rollouts[index].item()
            )
            output[f"curriculum/{name}/train_updates"] = float(
                self.train_updates[index].item()
            )
            output[f"curriculum/{name}/shell"] = float(
                self.current_shell[index].item()
            )
        return output

    def snapshot(self) -> dict[str, Any]:
        state = {}
        for index, name in enumerate(ACTIVE_INSTRUCTION_TYPES):
            state[name] = {
                "active_shell": int(self.current_shell[index].item()),
                "validation_success": float(
                    self.validation_success[index].item()
                ),
                "train_updates": int(self.train_updates[index].item()),
                "last_promoted_update": int(
                    self.last_promoted_update[index].item()
                ),
                "validation_rollouts": int(
                    self.validation_rollouts[index].item()
                ),
                "action_saturation": float(
                    self.action_saturation[index].item()
                ),
                "pending_success_sum": float(
                    self.pending_success_sum[index].item()
                ),
                "pending_rollouts": int(
                    self.pending_rollouts[index].item()
                ),
            }
        return {
            "profile": "smolvla_complex_v1_mjwarp",
            "updates": int(self.updates),
            "current_shell": {
                name: int(value)
                for name, value in zip(
                    ACTIVE_INSTRUCTION_TYPES,
                    self.current_shell.detach().cpu().tolist(),
                )
            },
            "frontier": {
                "config": {
                    "promotion_success": float(self.promotion_success),
                    "demotion_success": float(self.demotion_success),
                    "validation_rollouts_per_shell": int(
                        self.validation_rollouts_per_shell
                    ),
                    "min_train_updates_before_validation": int(
                        self.min_updates
                    ),
                    "max_shell_jump": 1,
                    "saturation_abort_threshold": float(
                        self.saturation_abort_threshold
                    ),
                },
                "state": state,
            },
        }

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        raw_snapshot = dict(snapshot or {})
        frontier = raw_snapshot.get("frontier")
        frontier_state = (
            dict(frontier.get("state") or {})
            if isinstance(frontier, Mapping)
            else {}
        )
        values = dict(raw_snapshot.get("current_shell") or {})
        for index, name in enumerate(ACTIVE_INSTRUCTION_TYPES):
            raw_state = dict(frontier_state.get(name) or {})
            shell_value = raw_state.get(
                "active_shell", values.get(name, None)
            )
            if shell_value is not None:
                self.current_shell[index] = max(
                    0, min(int(shell_value), _SHELL_COUNTS[index] - 1)
                )
            for key, target, dtype in (
                ("train_updates", self.train_updates, int),
                (
                    "last_promoted_update",
                    self.last_promoted_update,
                    int,
                ),
                (
                    "pending_success_sum",
                    self.pending_success_sum,
                    float,
                ),
                ("pending_rollouts", self.pending_rollouts, int),
                (
                    "validation_success",
                    self.validation_success,
                    float,
                ),
                (
                    "validation_rollouts",
                    self.validation_rollouts,
                    int,
                ),
                (
                    "action_saturation",
                    self.action_saturation,
                    float,
                ),
            ):
                if key in raw_state:
                    target[index] = dtype(raw_state[key])
        self.updates = int(
            raw_snapshot.get(
                "updates",
                int(self.train_updates.max().item()),
            )
        )


@dataclass(frozen=True)
class BatchedReset:
    instructions: tuple[str, ...]
    task_state: BatchedTaskState
    group_instruction_ids: Any
    group_shell_ids: Any
    horizons: Any
    physical_grasp: Any
    grasp_eligible: Any
    bilateral_contact_steps: Any
    previous_relative_position: Any
    previous_relative_quaternion: Any
    target_rest_height: Any
    group_ids: Any
    group_target_catalog_ids: Any | None = None
    # Per-world mask of the pick_up starts that began already holding the
    # object. They grasp at env step 0 by construction, so the post-grasp
    # diagnostics have to keep them apart from the worlds that earned a grasp.
    prelifted: Any | None = None
    # Per-world mask of the starts placed at the grasp point with the gripper
    # OPEN. Kept separate from `prelifted` because the two masks answer
    # different questions and only one of the consumers wants both: an aligned
    # start performs no approach (so the approach curriculum must not score it)
    # but is not holding anything (so the post-grasp diagnostics and the
    # episode-offset gate must not treat it as if it were).
    aligned: Any | None = None
    # Per-world point the approach cap is a radius around: the goal slot's XY and
    # the height that instruction's dense term pulls toward. None when the
    # random-workspace start is off, because then there is no cap.
    #
    # Published because auditing the cap from outside otherwise means rebuilding
    # this point, and rebuilding it is where the mistake lives: for a placement
    # task the receptacle's own centre sits a release height (0.10) plus the
    # gripper hang below the point the curriculum uses, which is more than every
    # rung on the ladder -- so an audit that measures to the receptacle reports a
    # 100% cap violation for a reset that is exactly right.
    curriculum_goal_xyz: Any | None = None


def goal_slots_for_reset(torch: Any, reset: BatchedReset) -> Any:
    """Slot the reward shapes toward, per world.

    Placement tasks are rewarded on the gripper->receptacle distance while the
    target object is already held, so their goal is the reference slot. Every
    other task drives toward the target object itself.

    Module level so audits share this definition instead of restating it. A
    placement episode starts holding its target, so measuring against the
    TARGET reads gripper slop and the post-release retreat -- it read -0.40
    once (phase-3 report §9.7) before the geometry was fixed, and a second
    copy of this rule is a second chance to get it backwards.
    """

    instruction_ids = reset.task_state.instruction_ids
    reference_slots = reset.task_state.reference_slots
    is_container = (
        instruction_ids == INSTRUCTION_TO_ID["put_into_plate"]
    ) | (instruction_ids == INSTRUCTION_TO_ID["put_into_bowl"])
    return torch.where(
        is_container & (reference_slots >= 0),
        reference_slots,
        reset.task_state.target_slots,
    )


class BatchedReverseFrontierResetter:
    def __init__(
        self,
        *,
        backend: Any,
        layout: RankLocalGroupLayout,
        curriculum: RankLocalCurriculum,
        rank: int,
        base_seed: int,
        instruction_types: Sequence[str] | None = None,
        allowed_objects: Sequence[str] | None = None,
        frontier_probability: float = 0.80,
        rehearsal_probability: float = 0.20,
        support_surface_z: float = 0.15,
        balanced_target_catalogs: bool = False,
        task_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        layout.validate()
        self.backend = backend
        self.layout = layout
        self.curriculum = curriculum
        self.rank = int(rank)
        self.base_seed = int(base_seed)
        self.frontier_probability = min(
            1.0, max(0.0, float(frontier_probability))
        )
        self.rehearsal_probability = float(rehearsal_probability)
        self.support_surface_z = float(support_surface_z)
        self.balanced_target_catalogs = bool(balanced_target_catalogs)
        metadata = dict(task_metadata or {})
        self.contact_based_grasp = (
            getattr(backend, "embodiment", ACTIVE_EMBODIMENT) == "widowx200"
        )

        def flag(key: str, default: bool = False) -> bool:
            value = metadata.get(key, default)
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)

        def number(key: str, default: float) -> float:
            try:
                return float(metadata.get(key, default))
            except (TypeError, ValueError):
                return float(default)

        def bounds(
            key: str, default: tuple[float, float]
        ) -> tuple[float, float]:
            raw = metadata.get(key, default)
            try:
                low, high = tuple(float(value) for value in raw)
            except (TypeError, ValueError):
                low, high = default
            return (min(low, high), max(low, high))

        # A 1 cm hover puts the pads through elongated objects at some yaws.
        # Keep open aligned/uncaught starts above the object instead of seeding
        # a wedged lift before the policy has executed a closing action.
        self.open_grasp_hover_height = max(
            number("open_grasp_hover_height", 0.04 if self.contact_based_grasp else 0.01),
            0.0,
        )

        self.random_workspace_gripper_start = flag(
            "random_workspace_gripper_start", False
        )
        self.force_caught_container_start = flag(
            "placement_start_with_caught_object", False
        )
        # Curriculum stages 5-6. 1.0 = every placement episode starts already
        # holding the object (stages 1-4); 0.0 = every one starts with it on the
        # desk and has to grasp it first. Annealed downward by the trainer once
        # the carry-only rungs are passed, the same shape as
        # pick_up_prelifted_group_fraction.
        self.caught_container_fraction = min(
            1.0, max(0.0, number("placement_caught_object_fraction", 1.0))
        )
        # Where the object sits relative to the receptacle on those stages.
        # The max is the stage-6 reach; the min keeps it out of the receptacle
        # itself, where "grasp it" and "it is already placed" would overlap.
        self.placement_grasp_object_min_distance = max(
            number("placement_grasp_object_min_distance", 0.06), 0.0
        )
        self.placement_grasp_object_max_distance = max(
            number("placement_grasp_object_max_distance", 0.10),
            self.placement_grasp_object_min_distance,
        )
        # Leave an uncaught placement object on its own lattice cell rather
        # than moving it to [min, max] from the receptacle. The lattice is
        # collision-free by construction; a relocated object is not, and on a
        # sector as small as the WidowX's it can land on the other receptacle.
        # The carry then spans the real cell spacing, which is the full task.
        self.placement_uncaught_object_at_cell = flag(
            "placement_uncaught_object_at_cell", False
        )
        # 32 decisions = 128 env steps. The oracle needs 77-119 for a
        # grasp-then-carry, against 35-47 for the carry alone, so this is the
        # measured cost of the grasp prefix plus headroom -- not a guess.
        self.placement_grasp_horizon_min_decisions = max(
            int(number("placement_grasp_horizon_min_decisions", 32)), 1
        )
        # Fraction of pick_up GRPO groups that start with the object ALREADY
        # grasped at its rest height on the desk, so the only task left is the
        # 5 cm lift. pick_up plateaus at a ~0.30 grasp rate while
        # post_grasp_rise_mean_m decays from 18 mm to 7-10 mm: the grasp lands
        # at env step ~27 of 64, so there is ample time and the policy simply
        # stops commanding up. An entropy floor and the ever_grasped ratchet
        # each delayed that decay without stopping it, so instead of waiting for
        # the lift to be DISCOVERED behind a grasp, these groups hand it the
        # grasp and give the lift its own dense signal from env step 0.
        #
        # Sampled per GROUP, never per candidate: GRPO normalizes the advantage
        # within a group, so a group whose eight candidates started from
        # different stages would score the spawn instead of the actions.
        self.pick_up_prelifted_group_fraction = min(
            1.0, max(0.0, number("pick_up_prelifted_group_fraction", 0.0))
        )
        # Groups that start ALIGNED at the grasp point with the gripper OPEN:
        # pads bracketing the object, nothing held yet. They must close and lift.
        #
        # The pre-grasped stage gave the lift its own dense signal and it worked
        # -- success from a pre-grasped start is 0.83 against 0.13 for the full
        # task. The descend-and-close transition never got the same treatment,
        # and it is the phase with the least gradient per update: it only
        # happens after an approach that succeeds 22-49% of the time, and it is
        # where the documented pressing failure lives (grasp quality and lift
        # measured ANTI-correlated at -0.786, object_press_depth the metric
        # added to watch it). Conversion given a grasp sits at ~0.6.
        #
        # Distinct from the pre-grasped stage in exactly one respect, and it is
        # the whole point: the gripper is open and no grasp is seeded, so the
        # closing action has to be learned rather than handed over.
        self.pick_up_aligned_group_fraction = min(
            1.0, max(0.0, number("pick_up_aligned_group_fraction", 0.0))
        )
        self.workspace_x_bounds = bounds(
            "ee_workspace_x_bounds", (-0.28, 0.28)
        )
        self.workspace_y_bounds = bounds(
            "ee_workspace_y_bounds", (-0.28, 0.28)
        )
        self.workspace_z_bounds = bounds(
            "ee_workspace_z_bounds", (0.30, 0.48)
        )
        # The far placement rung starts the gripper LOW, as if it had just
        # lifted the object off the desk, rather than already at the receptacle
        # hover height. Without this the Z confinement centres every rung on
        # `reference_z + release_height`, so the largest rung is far in XY and
        # already at the right height -- which is not the state a real
        # grasp-then-carry leaves the gripper in, and it is the one stage that
        # should rehearse the carry.
        #
        # Applied to container groups whose cap has reached
        # `placement_far_rung_min_cap`; below that the normal band is used.
        self.placement_far_rung_z_bounds = bounds(
            "placement_far_rung_z_bounds", self.workspace_z_bounds
        )
        self.placement_far_rung_min_cap = max(
            number("placement_far_rung_min_cap", float("inf")), 0.0
        )
        # A caught placement object travels with the sampled gripper. Its
        # centre must clear receptacle rims even on the low carry rungs.
        # Opt-in per embodiment; desk-level pickup/uncaught starts are separate.
        self.placement_caught_object_min_height = number(
            "placement_caught_object_min_height", float("-inf")
        )
        self.random_start_min_goal_distance = max(
            number("random_workspace_min_goal_xy_distance", 0.10), 0.0
        )
        # Approach curriculum: an upper bound on the EE start's XY distance from
        # its goal, set per-update by the trainer. inf disables the cap and
        # reproduces the historical full-workspace start distribution.
        self.random_start_max_goal_distance = float("inf")
        self.random_start_horizon_low = max(
            1, int(round(number("random_workspace_horizon_low", 21)))
        )
        self.random_start_horizon_high = max(
            self.random_start_horizon_low,
            int(round(number("random_workspace_horizon_high", 32))),
        )
        # Curriculum-coupled horizon: scale the episode length (in policy
        # decisions) with the current start-distance cap, since the batched
        # SmolVLA forward runs every decision -- a short reach needs far fewer
        # decisions than the fixed 32, so a short horizon cuts inference cost and
        # yields more group-starts per update. Interpolates linearly from
        # horizon_min at the initial cap to horizon_max at the final cap; falls
        # back to the fixed [low, high] sampling when disabled or the cap is inf.
        self.curriculum_horizon_coupling = flag(
            "curriculum_horizon_coupling_enabled", False
        )
        self.curriculum_horizon_min = max(
            1, int(round(number("curriculum_horizon_min", 8)))
        )
        self.curriculum_horizon_max = max(
            self.curriculum_horizon_min,
            int(round(number("curriculum_horizon_max", 32))),
        )
        self._horizon_cap_initial = max(
            number("random_workspace_start_distance_initial", 0.06), 1.0e-6
        )
        self._horizon_cap_final = max(
            number("random_workspace_start_distance_final", 0.34),
            self._horizon_cap_initial,
        )
        # Make the approach-curriculum cap bound the 3-D start distance, not just
        # XY. The rewards are 3-D (a bounded potential on the distance to a hover
        # point) but the cap only ever pulled the start in XY, so with a wide
        # ee_workspace_z_bounds a "3 cm" start was up to 0.25 m away once Z was
        # counted -- the easy regime the curriculum exists to create did not
        # exist, and the policy had to solve a near-full-reach descent to score
        # at the initial cap. With this on, the start Z is additionally confined
        # to the goal's shaping height +/- sqrt(cap^2 - dxy^2), so the cap means
        # what it says. The Z spread returns as the cap widens, so the policy
        # still has to learn descent -- just not before it can do anything else.
        self.curriculum_cap_includes_z = flag(
            "curriculum_cap_includes_z", False
        )
        self.move_to_approach_z = number("move_to_object_approach_z", 0.27)
    # 0.0075, the value MEASURED from the MJCF by
    # cdpr_gripper_geometry.load_cdpr_gripper_geometry: ee_platform sits 0.08 m
    # ABOVE ee_base and left_finger_pad sits 0.0875 m below that, so the pads are
    # 0.0075 m below the body ee_position tracks. The old 0.08 default was the
    # ee_platform offset, not the pad offset, and it put the reward's grasp point
    # 7.25 cm above the object -- pick_up then solved that reward accurately for
    # 10M steps while its grasp rate DECAYED and successes went 8/1024 -> 0/1024.
        self.pick_grasp_height_offset = number(
            "pick_grasp_height_offset", 0.0075
        )
        self.plate_release_height = number("put_plate_release_height", 0.045)
        self.bowl_release_height = number("put_bowl_release_height", 0.10)
        # Reset-on-drift: end a move-to trajectory once the EE has moved AWAY
        # from its goal for this many consecutive env steps, and freeze that
        # trajectory's GRPO return to the penalty. The return is the last active
        # step's reward, so a bare truncation would score the drifter at its
        # closer pre-drift point and reward drifting -- the penalty makes drift
        # explicitly bad while stopping the wasted steps (the freed record budget
        # is refilled with fresh starts). Disabled by default.
        self.reset_on_drift = flag("reset_on_drift_enabled", False)
        self.reset_on_drift_patience = max(
            1, int(round(number("reset_on_drift_patience", 4)))
        )
        self.reset_on_drift_penalty = float(
            number("reset_on_drift_penalty", 0.0)
        )
        # Deadband so sub-millimetre numerical jitter is not counted as drift.
        self.reset_on_drift_min_increase = max(
            0.0, number("reset_on_drift_min_increase_m", 0.001)
        )
        scene_min = min(4, max(1, int(number("min_scene_objects", 4))))
        scene_max = min(4, max(scene_min, int(number("max_scene_objects", 4))))
        self.scene_object_bounds = (scene_min, scene_max)
        self.scene_object_range = (scene_min, scene_max)
        # Object placement: a 3x3 lattice of this step, shifted as a whole by
        # +-scene_shift/2 and then per object by +-jitter/2. Defaults are the
        # values the move-to phase trained on; they are exposed so a VALIDATION
        # leg can scatter the objects without editing this file, and so any
        # change to them is visible in the config diff of the run that made it.
        #
        # The guard is the whole reason these are not free parameters. Two
        # objects must not be able to occupy the same place: the widest
        # realistic pair is plate 0.091 + bowl 0.057 = 0.148 m, and the closest
        # two objects can come is step - jitter. The common shift is exempt
        # because it moves every object by the same vector.
        self.scene_object_grid_step = max(
            0.0, number("scene_object_grid_step", 0.18)
        )
        self.scene_object_scene_shift = max(
            0.0, number("scene_object_scene_shift_m", 0.03)
        )
        self.scene_object_jitter = max(
            0.0, number("scene_object_jitter_m", 0.02)
        )
        minimum_separation = number("scene_object_min_separation_m", 0.148)
        realized_separation = (
            self.scene_object_grid_step - self.scene_object_jitter
        )
        if scene_max > 1 and realized_separation < minimum_separation:
            raise ValueError(
                "Object placement would let two objects overlap: grid step "
                f"{self.scene_object_grid_step:.3f} - jitter "
                f"{self.scene_object_jitter:.3f} = {realized_separation:.3f} m "
                f"< {minimum_separation:.3f} m (plate 0.091 + bowl 0.057). "
                "Widen scene_object_grid_step, or scatter the scene with "
                "scene_object_scene_shift_m instead -- a common shift moves "
                "every object together and costs no separation."
            )
        # An explicit object lattice, replacing the 3x3 grid. A serial arm's
        # reachable set is an annular sector, and the CDPR grid's corners fall
        # outside it (robots/widowx200/widowx200_mujoco/workspace.py,
        # `sector_lattice`). Four of the N cells are drawn per group, exactly
        # as four of the nine are on the grid; the shift and jitter apply the
        # same way. Unset keeps the grid and its generator stream untouched.
        raw_cells = metadata.get("scene_object_cells")
        self.scene_object_cells: tuple[tuple[float, float], ...] | None = None
        if raw_cells:
            cells = tuple(
                (float(cell[0]), float(cell[1])) for cell in raw_cells
            )
            if len(cells) < 4:
                raise ValueError(
                    f"scene_object_cells needs at least 4 cells, got {len(cells)}."
                )
            closest = min(
                ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
                for index, a in enumerate(cells)
                for b in cells[index + 1 :]
            )
            if closest - self.scene_object_jitter < minimum_separation:
                raise ValueError(
                    "scene_object_cells would let two objects overlap: closest "
                    f"cells {closest:.3f} m - jitter {self.scene_object_jitter:.3f} "
                    f"< {minimum_separation:.3f} m."
                )
            self.scene_object_cells = cells
        # Where an arm can put its tool: [centre_x, centre_y, r_min, r_max] in
        # world XY. Sampled gripper starts and the on-desk object of an
        # uncaught placement start are projected radially into it. The CDPR's
        # box workspace needs nothing of the kind; on the WidowX a start the
        # IK cannot reach would be clamped onto the reach boundary AFTER a
        # caught object had been placed at the requested point, and the object
        # would fall out of a hand that is not there.
        raw_annulus = metadata.get("reach_annulus")
        self.reach_annulus: tuple[float, float, float, float] | None = None
        if raw_annulus:
            cx, cy, r_min, r_max = (float(value) for value in raw_annulus)
            if not 0.0 <= r_min < r_max:
                raise ValueError(f"reach_annulus radii must satisfy 0 <= min < max: {raw_annulus}")
            self.reach_annulus = (cx, cy, r_min, r_max)
        # Range of the sampled start yaw. The CDPR's yaw hinge spans a full
        # turn; the WidowX wrist is kept within +-pi/2 (a parallel gripper is
        # symmetric under a half turn), so a caught object must be aligned
        # to a yaw the arm will actually take.
        self.ee_start_yaw_range = bounds(
            "ee_start_yaw_range", (-math.pi, math.pi)
        )
        self.torch = backend.torch
        self.device = backend.device
        instruction_ids = resolve_mjwarp_instruction_ids(instruction_types)
        catalog_ids = resolve_mjwarp_catalog_ids(allowed_objects)
        # Catalogs that stay in the SCENE but are never chosen as the language
        # target. `target_object_pool` in the config does not do this -- nothing
        # on the MJWarp path reads it (only validate_cdpr_policy and openvla_oft
        # do), so editing it silently changes nothing and the excluded object
        # keeps being trained on. Verified empirically: banana was still the
        # target in every reference episode after being removed from that pool.
        #
        # Removing an object from `task.target_objects` instead would drop it
        # from the scene entirely and shift the visual distribution the
        # warm-start weights were trained against, which is a different and
        # larger change than "do not ask for this one".
        excluded = {
            str(name)
            for name in (metadata.get("excluded_target_catalogs") or ())
        }
        graspable_ids = tuple(
            value
            for value in catalog_ids
            if ACTIVE_CDPR_CATALOGS[value] in GRASPABLE_CDPR_CATALOGS
            and ACTIVE_CDPR_CATALOGS[value] not in excluded
        )
        if not graspable_ids:
            move_to_id = INSTRUCTION_TO_ID["move_to_object"]
            if any(task_id != move_to_id for task_id in instruction_ids):
                raise ValueError(
                    "Non-move MJWarp tasks require at least one graspable "
                    "catalog in --allowed-objects."
                )
            # The tensor is still sampled before the task-specific torch.where;
            # for a move-only run its value is never selected.
            graspable_ids = catalog_ids
        # Per-instruction approach-curriculum caps; inf everywhere means the cap
        # is disabled. set_random_start_max_goal_distance rewrites this.
        self._start_cap_table = self.torch.full(
            (len(ACTIVE_INSTRUCTION_TYPES),),
            float("inf"),
            dtype=self.torch.float32,
            device=self.device,
        )
        self.instruction_ids = self.torch.tensor(
            instruction_ids, dtype=self.torch.int64, device=self.device
        )
        self.target_catalog_ids = self.torch.tensor(
            catalog_ids, dtype=self.torch.int64, device=self.device
        )
        self.graspable_target_catalog_ids = self.torch.tensor(
            graspable_ids, dtype=self.torch.int64, device=self.device
        )

    def set_scene_object_range(self, low: int, high: int) -> None:
        """Clamp the per-group active object count for curriculum schedules."""

        scene_min, scene_max = self.scene_object_bounds
        low = min(scene_max, max(scene_min, int(low)))
        high = min(scene_max, max(low, int(high)))
        self.scene_object_range = (low, high)

    def set_prelifted_group_fraction(self, fraction: float) -> None:
        """Set the pre-grasped group fraction, per update, from the curriculum.

        Sampled per group inside reset(), so changing it here takes effect on
        the next batch and never mixes stages within a group.
        """

        self.pick_up_prelifted_group_fraction = min(
            1.0, max(0.0, float(fraction))
        )

    def set_caught_container_fraction(self, fraction: float) -> None:
        """Set the share of placement groups that start already holding.

        Sampled per group inside reset(), so a change here takes effect on the
        next batch and never mixes stages within a group.
        """

        self.caught_container_fraction = min(1.0, max(0.0, float(fraction)))

    def set_random_start_max_goal_distance(
        self, value: float | Mapping[int, float]
    ) -> None:
        """Cap the EE start's XY distance from its goal (approach curriculum).

        Accepts a scalar (one cap for every instruction) or a mapping from
        instruction id to cap. The per-instruction form exists because a shared
        cap driven by the mixed pass rate advances on the easiest task in the
        run: with put_into_plate passing and pick_up at zero, one global gate
        widens the starts for pick_up too and starves it of the close starts it
        still needs. Each instruction now climbs on its own success.

        A non-positive or non-finite value disables the cap for that
        instruction, restoring the full-workspace start distribution.
        """

        def sanitize(raw: Any) -> float:
            try:
                distance = float(raw)
            except (TypeError, ValueError):
                return float("inf")
            if not distance > 0.0 or distance == float("inf"):
                return float("inf")
            return distance

        if isinstance(value, Mapping):
            caps = {int(key): sanitize(raw) for key, raw in value.items()}
            self._start_cap_table = self.torch.tensor(
                [
                    caps.get(index, float("inf"))
                    for index in range(len(ACTIVE_INSTRUCTION_TYPES))
                ],
                dtype=self.torch.float32,
                device=self.device,
            )
            finite = [cap for cap in caps.values() if cap != float("inf")]
            # Scalar mirror kept for diagnostics and for callers that still read
            # the attribute; the tensor is what reset() actually applies.
            self.random_start_max_goal_distance = (
                max(finite) if finite else float("inf")
            )
            return
        distance = sanitize(value)
        self.random_start_max_goal_distance = distance
        self._start_cap_table = self.torch.full(
            (len(ACTIVE_INSTRUCTION_TYPES),),
            distance,
            dtype=self.torch.float32,
            device=self.device,
        )

    def _project_into_reach(self, xy: Any) -> Any:
        """Move XY points radially into ``reach_annulus``; inside ones stay."""

        cx, cy, r_min, r_max = self.reach_annulus
        centre = self.torch.tensor((cx, cy), dtype=xy.dtype, device=xy.device)
        offset = xy - centre
        radius = self.torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        scale = radius.clamp(r_min, r_max) / radius.clamp_min(1.0e-6)
        return centre + offset * scale

    def _generator(self, update_index: int, round_index: int) -> Any:
        generator = self.torch.Generator(device=self.device)
        seed = (
            self.base_seed
            + self.rank * 1_000_003
            + int(update_index) * 10_000_019
            + int(round_index) * 100_003
        )
        generator.manual_seed(int(seed))
        return generator

    def reset(
        self,
        *,
        update_index: int,
        round_index: int,
        allow_prelifted: bool = True,
        force_uncaught_container: bool = False,
    ) -> BatchedReset:
        """Build one rank-local batch of starts.

        ``allow_prelifted`` is False for held-out validation: the pre-grasped
        pick_up stage is a TRAINING aid, and letting it into validation would
        mean the held-out success rate -- the number that says whether the aid
        worked -- was partly measured on episodes that were handed the grasp.

        ``force_uncaught_container`` is the same argument for placement, and it
        was missing for a whole phase. ``caught_container_fraction`` is also a
        training aid: it hands the episode its grasp. Phase 6 annealed it only
        as far as 0.8, so the in-run validation that steered the run was 80-90%
        carry-only episodes and measured the OLD task while the run was
        supposedly learning the composed one. Measured afterwards under an
        explicit uncaught protocol, the run's peak checkpoint scored composed
        plate 0.0689 and bowl 0.0147 against the seed's 0.0935 and 0.0265 --
        that is, 2.25M steps bought nothing the caught-dominated metric could
        see, because the metric moved with the knob rather than with the
        policy.

        True forces every container group uncaught regardless of the
        curriculum's current fraction. Note this CHANGES the validation reset
        distribution, so a composed leg is not comparable with the caught
        numbers from the same run -- which is why the trainer reports it under
        its own metric prefix rather than replacing the existing one.
        """

        torch = self.torch
        generator = self._generator(update_index, round_index)
        groups = int(self.layout.groups_per_rank)
        group_size = int(self.layout.group_size)
        worlds = int(self.layout.worlds_per_rank)
        group_ids = torch.arange(
            groups, dtype=torch.int64, device=self.device
        )
        configured_tasks = self.instruction_ids
        eligible_tasks = (
            configured_tasks
            if self.random_workspace_gripper_start
            else configured_tasks[
                self.curriculum.current_shell.index_select(
                    0, configured_tasks
                )
                < self.curriculum._shell_max.index_select(
                    0, configured_tasks
                )
            ]
        )
        if int(eligible_tasks.numel()) == 0:
            eligible_tasks = configured_tasks
        sampled_task_index = torch.randint(
            0,
            int(eligible_tasks.numel()),
            (groups,),
            generator=generator,
            device=self.device,
        )
        task_group = eligible_tasks.index_select(0, sampled_task_index)
        frontier_shell = (
            torch.zeros_like(task_group)
            if self.random_workspace_gripper_start
            else self.curriculum.current_shell.index_select(0, task_group)
        )
        rehearsal = (
            torch.rand((groups,), generator=generator, device=self.device)
            >= self.frontier_probability
        ) & (self.rehearsal_probability > 0.0) & (frontier_shell > 0)
        rehearsal_shell = torch.floor(
            torch.rand((groups,), generator=generator, device=self.device)
            * (frontier_shell.to(dtype=torch.float32) + 1.0)
        ).to(dtype=torch.int64)
        shell_group = torch.where(rehearsal, rehearsal_shell, frontier_shell)
        horizon_low = torch.tensor(
            _SHELL_HORIZON_LOW, dtype=torch.int64, device=self.device
        ).index_select(0, shell_group)
        horizon_high = torch.tensor(
            _SHELL_HORIZON_HIGH, dtype=torch.int64, device=self.device
        ).index_select(0, shell_group)
        horizon_group = horizon_low + torch.floor(
            torch.rand((groups,), generator=generator, device=self.device)
            * (horizon_high - horizon_low + 1).to(dtype=torch.float32)
        ).to(dtype=torch.int64)
        action_low = torch.tensor(
            _SHELL_ACTION_LOW, dtype=torch.int64, device=self.device
        ).index_select(0, shell_group)
        action_high = torch.tensor(
            _SHELL_ACTION_HIGH, dtype=torch.int64, device=self.device
        ).index_select(0, shell_group)
        target_action_low = torch.maximum(
            action_low, (horizon_group - 1) * 4 + 1
        )
        target_action_high = torch.minimum(action_high, horizon_group * 4)
        target_action_steps = target_action_low + torch.floor(
            torch.rand((groups,), generator=generator, device=self.device)
            * (target_action_high - target_action_low + 1).to(
                dtype=torch.float32
            )
        ).to(dtype=torch.int64)
        if self.random_workspace_gripper_start:
            # Per-group cap: each group runs one instruction, and each
            # instruction carries its own approach-curriculum cap.
            cap_group = self._start_cap_table.index_select(0, task_group)
            cap_active = torch.isfinite(cap_group) & (cap_group > 0.0)
            if self.curriculum_horizon_coupling and bool(cap_active.any().item()):
                span = max(
                    self._horizon_cap_final - self._horizon_cap_initial, 1.0e-6
                )
                frac = (
                    (cap_group - self._horizon_cap_initial) / span
                ).clamp(0.0, 1.0)
                coupled = (
                    self.curriculum_horizon_min
                    + frac
                    * float(
                        self.curriculum_horizon_max
                        - self.curriculum_horizon_min
                    )
                ).round().to(dtype=torch.int64)
                # Groups whose instruction has no cap keep the sampled horizon.
                uncapped_horizon = torch.randint(
                    self.random_start_horizon_low,
                    self.random_start_horizon_high + 1,
                    (groups,),
                    generator=generator,
                    device=self.device,
                    dtype=torch.int64,
                )
                horizon_group = torch.where(
                    cap_active, coupled, uncapped_horizon
                )
            else:
                horizon_group = torch.randint(
                    self.random_start_horizon_low,
                    self.random_start_horizon_high + 1,
                    (groups,),
                    generator=generator,
                    device=self.device,
                    dtype=torch.int64,
                )
            target_action_steps = (
                horizon_group * 4
            )
        travel_group = (
            (target_action_steps.to(dtype=torch.float32) - 0.5)
            .clamp_min(0.5)
            * 0.015
            * 0.44
        )

        target_pool = self.target_catalog_ids
        if self.balanced_target_catalogs:
            target_positions = (
                torch.arange(
                    groups, dtype=torch.int64, device=self.device
                )
                + self.rank * groups
                + int(round_index) * groups
            ) % int(target_pool.numel())
        else:
            target_positions = torch.randint(
                0,
                int(target_pool.numel()),
                (groups,),
                generator=generator,
                device=self.device,
            )
        move_target_catalog = target_pool.index_select(0, target_positions)
        graspable_pool = self.graspable_target_catalog_ids
        if self.balanced_target_catalogs:
            graspable_positions = (
                torch.arange(
                    groups, dtype=torch.int64, device=self.device
                )
                + self.rank * groups
                + int(round_index) * groups
            ) % int(graspable_pool.numel())
        else:
            graspable_positions = torch.randint(
                0,
                int(graspable_pool.numel()),
                (groups,),
                generator=generator,
                device=self.device,
            )
        graspable_target_catalog = graspable_pool.index_select(
            0,
            graspable_positions,
        )
        move_to_task = task_group == INSTRUCTION_TO_ID["move_to_object"]
        pick_up_task = task_group == INSTRUCTION_TO_ID["pick_up"]
        target_catalog = torch.where(
            move_to_task, move_target_catalog, graspable_target_catalog
        )
        target_pool_positions = (
            target_catalog[:, None] == target_pool[None, :]
        ).to(dtype=torch.int64).argmax(dim=1)
        distractor_offsets = torch.arange(
            4, dtype=torch.int64, device=self.device
        )
        catalog_positions = (
            target_pool_positions[:, None] + distractor_offsets[None, :]
        ) % int(target_pool.numel())
        catalogs_group = target_pool.index_select(
            0,
            catalog_positions.reshape(-1),
        ).reshape(groups, 4)
        catalogs_group[:, 0] = target_catalog
        is_bowl = task_group == ACTIVE_INSTRUCTION_TYPES.index("put_into_bowl")
        is_plate = task_group == ACTIVE_INSTRUCTION_TYPES.index("put_into_plate")
        is_container = is_bowl | is_plate
        catalogs_group[:, 1] = torch.where(
            is_bowl,
            torch.full_like(target_catalog, _BOWL_CATALOG_ID),
            torch.where(
                is_plate,
                torch.full_like(target_catalog, _PLATE_CATALOG_ID),
                catalogs_group[:, 1],
            ),
        )
        catalogs_group[:, 2] = torch.where(
            is_bowl,
            torch.full_like(target_catalog, _PLATE_CATALOG_ID),
            torch.where(
                is_plate,
                torch.full_like(target_catalog, _BOWL_CATALOG_ID),
                catalogs_group[:, 2],
            ),
        )

        is_relation_task = (
            task_group
            == ACTIVE_INSTRUCTION_TYPES.index("move_left_of_object")
        ) | (
            task_group
            == ACTIVE_INSTRUCTION_TYPES.index("move_right_of_object")
        )
        is_between_task = task_group == ACTIVE_INSTRUCTION_TYPES.index(
            "move_between_objects"
        )
        required_slots = torch.ones_like(task_group)
        required_slots = torch.where(
            is_relation_task, torch.full_like(task_group, 2), required_slots
        )
        required_slots = torch.where(
            is_container | is_between_task,
            torch.full_like(task_group, 3),
            required_slots,
        )
        scene_low, scene_high = self.scene_object_range
        active_object_counts = torch.randint(
            int(scene_low),
            int(scene_high) + 1,
            (groups,),
            generator=generator,
            dtype=torch.int64,
            device=self.device,
        )
        active_object_counts = torch.maximum(
            active_object_counts, required_slots
        )
        active_slots = (
            torch.arange(4, dtype=torch.int64, device=self.device)[None, :]
            < active_object_counts[:, None]
        )
        catalogs_group = torch.where(
            active_slots,
            catalogs_group,
            torch.full_like(catalogs_group, INACTIVE_CATALOG_ID),
        )

        # Move-to previously always named the slot-0 object, and slot 0 always
        # sat on the same lattice point, so every instruction meant the same
        # place and neither language nor vision could matter. Put the named
        # catalog in a random ACTIVE slot for move-to groups (swap with slot 0
        # so all four catalogs stay distinct). Manipulation tasks keep slot 0 as
        # the handled object because their container logic assumes slots 0/1/2.
        group_rows = torch.arange(
            groups, dtype=torch.int64, device=self.device
        )
        is_move_to_group = task_group == INSTRUCTION_TO_ID["move_to_object"]
        sampled_slot = (
            torch.rand((groups,), generator=generator, device=self.device)
            * active_object_counts.to(dtype=torch.float32)
        ).to(dtype=torch.int64).clamp(0, 3)
        target_slot_group = torch.where(
            is_move_to_group, sampled_slot, torch.zeros_like(sampled_slot)
        )
        slot_zero_catalog = catalogs_group[:, 0].clone()
        selected_catalog = catalogs_group[
            group_rows, target_slot_group
        ].clone()
        catalogs_group[group_rows, target_slot_group] = slot_zero_catalog
        catalogs_group[:, 0] = selected_catalog

        catalogs = catalogs_group.repeat_interleave(group_size, dim=0)

        all_worlds = torch.arange(
            worlds, dtype=torch.int64, device=self.device
        )
        self.backend.reset_worlds(all_worlds)
        self.backend.set_object_catalogs(catalogs)

        # Objects are drawn from a 3x3 candidate grid (9 cells) instead of the
        # old 4 fixed points: each group takes a random 4-cell subset, so the
        # target lands anywhere on the desk instead of one 7.6 cm box.
        # Separation: spacing 0.18 - 2*jitter 0.01 = 0.16 m, above the widest
        # realistic pair (plate 0.091 + bowl 0.057 = 0.148); the four slots
        # always hold distinct catalogs, so two plates can never coincide.
        # Framing: max |coord| = 0.18 + 0.01 + 0.015 = 0.205 m, inside the
        # ~0.23 m half-width the dollied-in overview camera still covers at the
        # near edge of the desk.
        if self.scene_object_cells is not None:
            cell_table = torch.tensor(
                self.scene_object_cells, dtype=torch.float32, device=self.device
            )
            cell_choice = torch.rand(
                (groups, int(cell_table.shape[0])),
                generator=generator,
                device=self.device,
            ).argsort(dim=1)[:, :4]
            cell_xy = cell_table.index_select(0, cell_choice.reshape(-1)).reshape(
                groups, 4, 2
            )
        else:
            grid_coordinates = torch.tensor(
                (-self.scene_object_grid_step, 0.0, self.scene_object_grid_step),
                dtype=torch.float32,
                device=self.device,
            )
            cell_choice = torch.rand(
                (groups, 9), generator=generator, device=self.device
            ).argsort(dim=1)[:, :4]
            cell_xy = torch.stack(
                (
                    grid_coordinates.index_select(
                        0, (cell_choice % 3).reshape(-1)
                    ).reshape(groups, 4),
                    grid_coordinates.index_select(
                        0, (cell_choice // 3).reshape(-1)
                    ).reshape(groups, 4),
                ),
                dim=-1,
            )
        # Common shift moves the whole scene without changing separation, so it
        # is the cheap way to make the lattice stop being a lattice: widen it
        # and the same nine cells stop landing on the same nine points. Jitter
        # is per object and therefore eats into the separation, which is why
        # only that one is checked against it (see __init__).
        scene_shift = (
            torch.rand(
                (groups, 1, 2), generator=generator, device=self.device
            )
            - 0.5
        ) * self.scene_object_scene_shift
        jitter = (
            torch.rand(
                (groups, 4, 2), generator=generator, device=self.device
            )
            - 0.5
        ) * self.scene_object_jitter
        object_xy_group = cell_xy + scene_shift + jitter
        rest_height = torch.tensor(
            _REST_HEIGHT, dtype=torch.float32, device=self.device
        ).index_select(
            0, catalogs_group.clamp_min(0).reshape(-1)
        ).reshape(groups, 4)
        rest_height = torch.where(
            active_slots, rest_height, torch.zeros_like(rest_height)
        )
        object_z_group = self.support_surface_z + rest_height
        object_positions_group = torch.cat(
            (object_xy_group, object_z_group[..., None]), dim=-1
        )
        # Inactive slots return to the XML park poses far outside the desk and
        # every camera frustum; their collision geoms are already disabled.
        parked_positions = torch.tensor(
            (
                (-4.0, -4.0, 4.0),
                (-4.0, 4.0, 4.0),
                (4.0, -4.0, 4.0),
                (4.0, 4.0, 4.0),
            ),
            dtype=torch.float32,
            device=self.device,
        )
        object_positions_group = torch.where(
            active_slots[:, :, None],
            object_positions_group,
            parked_positions[None, :, :],
        )

        # target_slot_group was chosen above (random active slot for move-to,
        # slot 0 for every manipulation task).
        reference_slot_group = torch.where(
            is_container
            | (
                (task_group >= ACTIVE_INSTRUCTION_TYPES.index("move_left_of_object"))
                & ~pick_up_task
            ),
            torch.ones_like(target_slot_group),
            torch.full_like(target_slot_group, -1),
        )
        second_reference_slot_group = torch.where(
            task_group == ACTIVE_INSTRUCTION_TYPES.index("move_between_objects"),
            torch.full_like(target_slot_group, 2),
            torch.full_like(target_slot_group, -1),
        )
        rows = torch.arange(groups, dtype=torch.int64, device=self.device)
        reference = object_positions_group[rows, reference_slot_group.clamp_min(0)]
        ee_group = (
            torch.rand(
                (groups, 3), generator=generator, device=self.device
            )
            - 0.5
        )
        ee_group[:, 0:2] *= 0.40
        ee_group[:, 2] = 0.40
        if self.random_workspace_gripper_start:
            random_unit = torch.rand(
                (groups, 3), generator=generator, device=self.device
            )
            workspace_low = torch.tensor(
                (
                    self.workspace_x_bounds[0],
                    self.workspace_y_bounds[0],
                    self.workspace_z_bounds[0],
                ),
                dtype=torch.float32,
                device=self.device,
            )
            workspace_high = torch.tensor(
                (
                    self.workspace_x_bounds[1],
                    self.workspace_y_bounds[1],
                    self.workspace_z_bounds[1],
                ),
                dtype=torch.float32,
                device=self.device,
            )
            ee_group = workspace_low + random_unit * (
                workspace_high - workspace_low
            )
        random_angle = (
            torch.rand((groups,), generator=generator, device=self.device)
            * (2.0 * torch.pi)
        )
        random_direction = torch.stack(
            (torch.cos(random_angle), torch.sin(random_angle)), dim=-1
        )
        target_position = object_positions_group[:, 0].clone()
        initial_target_group = target_position.clone()
        baseline_direction = random_direction.clone()

        move_to_mask = (
            task_group == ACTIVE_INSTRUCTION_TYPES.index("move_to_object")
        )
        move_to_distance = 0.02 + travel_group
        move_to_ee = target_position.clone()
        move_to_ee[:, :2] = (
            target_position[:, :2]
            + random_direction * move_to_distance[:, None]
        )
        move_to_ee[:, 2] = 0.40
        if not self.random_workspace_gripper_start:
            ee_group = torch.where(
                move_to_mask[:, None], move_to_ee, ee_group
            )

        push_left = task_group == ACTIVE_INSTRUCTION_TYPES.index("push_left")
        push_right = task_group == ACTIVE_INSTRUCTION_TYPES.index("push_right")
        is_push = push_left | push_right
        push_sign = torch.where(
            push_left,
            torch.full((groups,), -1.0, device=self.device),
            torch.ones((groups,), device=self.device),
        )
        push_remaining = torch.minimum(
            torch.full((groups,), 0.08, device=self.device),
            target_action_steps.to(dtype=torch.float32) * 0.0075,
        )
        push_progress = (0.08 - push_remaining).clamp_min(0.0)
        push_initial = target_position.clone()
        push_initial[:, 0] -= push_sign * push_progress
        initial_target_group = torch.where(
            is_push[:, None], push_initial, initial_target_group
        )
        push_gap = torch.where(
            shell_group == 0,
            torch.full((groups,), 0.008, device=self.device),
            0.018 + (0.4 * push_remaining).clamp(max=0.04),
        )
        push_ee = target_position.clone()
        push_ee[:, 0] -= push_sign * push_gap
        push_ee[:, 1] += (
            torch.rand((groups,), generator=generator, device=self.device)
            - 0.5
        ) * 0.016
        push_ee[:, 2] = target_position[:, 2] + 0.045
        ee_group = torch.where(is_push[:, None], push_ee, ee_group)

        relation_left = (
            task_group == ACTIVE_INSTRUCTION_TYPES.index("move_left_of_object")
        )
        relation_right = (
            task_group == ACTIVE_INSTRUCTION_TYPES.index("move_right_of_object")
        )
        is_relation = relation_left | relation_right
        relation_sign = torch.where(
            relation_left,
            torch.full((groups,), -1.0, device=self.device),
            torch.ones((groups,), device=self.device),
        )
        between = (
            task_group == ACTIVE_INSTRUCTION_TYPES.index("move_between_objects")
        )
        second_reference = object_positions_group[:, 2]
        placement_task = is_container | is_relation | between
        grasp_learning = (
            (
                task_group
                == ACTIVE_INSTRUCTION_TYPES.index("put_into_plate")
            )
            | is_relation
            | between
        ) & (shell_group >= 5)
        if self.force_caught_container_start:
            grasp_learning &= ~is_container
        # Curriculum stages 5-6: a fraction of container groups start with the
        # object ON THE DESK near the receptacle and the gripper above it, so
        # the episode is grasp-then-carry rather than carry-only. Drawn per
        # GROUP so all eight GRPO candidates share a stage and are comparable.
        #
        # Deliberately NOT routed through `grasp_learning`: that path is gated
        # on `shell_group >= 5`, which belongs to the Reverse Frontier shell
        # machinery this phase disables, so reusing it would make the stage
        # silently depend on a system that is switched off.
        caught_fraction = (
            0.0 if force_uncaught_container else float(self.caught_container_fraction)
        )
        if force_uncaught_container:
            # No draw at all: every container group is uncaught, so the
            # generator stream is untouched and the composed leg's scenes are
            # the caught leg's scenes with the handed-over grasp removed. A
            # rand() here would ALSO reshuffle the scenes, and the composed
            # number would then differ from the caught one for two reasons at
            # once.
            uncaught_container = is_container.clone()
        elif caught_fraction < 1.0:
            uncaught_container = is_container & (
                torch.rand((groups,), generator=generator, device=self.device)
                >= caught_fraction
            )
        else:
            # Draw nothing while the stage is off, so the generator stream --
            # and therefore every start this resetter produces -- is
            # byte-identical to the run before this knob existed.
            uncaught_container = torch.zeros_like(is_container)
        held_group = placement_task & ~grasp_learning & ~uncaught_container
        # A horizon FLOOR for those groups, and for those groups only. The
        # budget is otherwise coupled to the approach cap, which is a statement
        # about how far the gripper starts from its goal -- and a stage-5
        # episode has to make a grasp first, which costs the same ~30 env steps
        # no matter how close the receptacle is. Measured on the reference
        # harness: at the near rungs' 64-step budget stage 5 scores 0/6 with
        # every episode running to the end and nothing terminating, while at
        # 128 steps it is 4/6 at reward 3.28-3.49, taking 77-119 steps.
        #
        # Trap #2 of the campaign in a new place: the coupled budget starves
        # the phase whose step cost does not shrink with distance. Raising the
        # floor for everyone would instead pay that cost on every carry-only
        # rung, which is most of the run.
        if bool(uncaught_container.any().item()):
            horizon_group = torch.where(
                uncaught_container,
                torch.maximum(
                    horizon_group,
                    torch.full_like(
                        horizon_group,
                        int(self.placement_grasp_horizon_min_decisions),
                    ),
                ),
                horizon_group,
            )
        shell_zero = shell_group == 0

        placement_goal = target_position.clone()
        container_goal = reference.clone()
        container_goal[:, 2] = reference[:, 2] + torch.where(
            is_bowl,
            torch.full((groups,), 0.035, device=self.device),
            torch.full((groups,), 0.035, device=self.device),
        )
        placement_goal = torch.where(
            is_container[:, None], container_goal, placement_goal
        )
        relation_goal = reference.clone()
        relation_goal[:, 0] += relation_sign * 0.10
        relation_goal[:, 2] = torch.maximum(
            target_position[:, 2], reference[:, 2] + 0.035
        )
        placement_goal = torch.where(
            is_relation[:, None], relation_goal, placement_goal
        )
        between_goal = 0.5 * (reference + second_reference)
        between_goal[:, 2] = torch.maximum(
            target_position[:, 2], between_goal[:, 2] + 0.035
        )
        placement_goal = torch.where(
            between[:, None], between_goal, placement_goal
        )
        # None outside the random-workspace path: there is no approach cap there,
        # so there is no point for it to be a radius around, and publishing a
        # plausible-looking zero would be worse than publishing nothing.
        curriculum_goal_group: Any = None
        if self.random_workspace_gripper_start:
            # The move-to target is a RANDOM active slot (the named catalog is
            # swapped into target_slot_group), so the curriculum must measure
            # against that slot, not slot 0. With slot 0 the start was pulled
            # within the cap of the wrong object whenever the scene held more
            # than one: at cap 0.03 the mean XY distance to the real target was
            # 0.204 m, i.e. the approach curriculum did nothing at all. Latent
            # while scenes hold one object (the sampled slot is then always 0)
            # and live from the first object-count unlock.
            goal_target = object_positions_group[group_rows, target_slot_group]
            random_goal = torch.where(
                is_container[:, None], reference, goal_target
            )
            # Per-group cap (each group runs a single instruction, and each
            # instruction owns its own approach-curriculum cap).
            max_goal_distance = self._start_cap_table.index_select(0, task_group)
            curriculum_active = torch.isfinite(max_goal_distance) & (
                max_goal_distance > 0.0
            )
            any_curriculum = bool(curriculum_active.any().item())
            # Keep the floor strictly below the cap so the early close starts are
            # not rejected back out to the workspace edge, which would defeat the
            # approach curriculum.
            effective_min_goal_distance = torch.where(
                curriculum_active,
                torch.minimum(
                    torch.full_like(
                        max_goal_distance, self.random_start_min_goal_distance
                    ),
                    0.5 * max_goal_distance,
                ),
                torch.full_like(
                    max_goal_distance, self.random_start_min_goal_distance
                ),
            )
            for _ in range(6):
                too_close = (
                    torch.linalg.vector_norm(
                        ee_group[:, :2] - random_goal[:, :2], dim=-1
                    )
                    < effective_min_goal_distance
                )
                replacement = torch.rand(
                    (groups, 2), generator=generator, device=self.device
                )
                replacement[:, 0] = (
                    self.workspace_x_bounds[0]
                    + replacement[:, 0]
                    * (
                        self.workspace_x_bounds[1]
                        - self.workspace_x_bounds[0]
                    )
                )
                replacement[:, 1] = (
                    self.workspace_y_bounds[0]
                    + replacement[:, 1]
                    * (
                        self.workspace_y_bounds[1]
                        - self.workspace_y_bounds[0]
                    )
                )
                ee_group[:, :2] = torch.where(
                    too_close[:, None], replacement, ee_group[:, :2]
                )
            too_close = (
                torch.linalg.vector_norm(
                    ee_group[:, :2] - random_goal[:, :2], dim=-1
                )
                < effective_min_goal_distance
            )
            if bool(too_close.any().item()):
                corners = torch.tensor(
                    (
                        (
                            self.workspace_x_bounds[0],
                            self.workspace_y_bounds[0],
                        ),
                        (
                            self.workspace_x_bounds[0],
                            self.workspace_y_bounds[1],
                        ),
                        (
                            self.workspace_x_bounds[1],
                            self.workspace_y_bounds[0],
                        ),
                        (
                            self.workspace_x_bounds[1],
                            self.workspace_y_bounds[1],
                        ),
                    ),
                    dtype=torch.float32,
                    device=self.device,
                )
                corner_distance = torch.linalg.vector_norm(
                    corners[None, :, :] - random_goal[:, None, :2],
                    dim=-1,
                )
                farthest_corner = corners.index_select(
                    0, corner_distance.argmax(dim=1)
                )
                ee_group[:, :2] = torch.where(
                    too_close[:, None], farthest_corner, ee_group[:, :2]
                )
                remaining_too_close = (
                    torch.linalg.vector_norm(
                        ee_group[:, :2] - random_goal[:, :2], dim=-1
                    )
                    < effective_min_goal_distance
                )
                if bool(remaining_too_close.any().item()):
                    raise ValueError(
                        "The configured EE workspace cannot satisfy "
                        "random_workspace_min_goal_xy_distance."
                    )

            if any_curriculum:
                # Pull any start that is beyond its instruction's curriculum cap
                # in toward the goal, to a random distance in the feasible
                # annulus [effective_min, cap], preserving its sampled direction.
                # Clamp back into the workspace box so the start stays reachable.
                offset = ee_group[:, :2] - random_goal[:, :2]
                distance = torch.linalg.vector_norm(
                    offset, dim=-1, keepdim=True
                )
                too_far = curriculum_active & (
                    distance.squeeze(-1) > max_goal_distance
                )
                if bool(too_far.any().item()):
                    direction = offset / distance.clamp_min(1.0e-6)
                    # Uncapped instructions carry an inf cap; zero their span so
                    # no inf/NaN is produced in the discarded branch.
                    span = torch.where(
                        curriculum_active,
                        (
                            max_goal_distance - effective_min_goal_distance
                        ).clamp_min(0.0),
                        torch.zeros_like(effective_min_goal_distance),
                    )
                    sampled = effective_min_goal_distance[:, None] + torch.rand(
                        (groups, 1), generator=generator, device=self.device
                    ) * span[:, None]
                    pulled = random_goal[:, :2] + direction * sampled
                    pulled[:, 0] = pulled[:, 0].clamp(
                        self.workspace_x_bounds[0], self.workspace_x_bounds[1]
                    )
                    pulled[:, 1] = pulled[:, 1].clamp(
                        self.workspace_y_bounds[0], self.workspace_y_bounds[1]
                    )
                    ee_group[:, :2] = torch.where(
                        too_far[:, None], pulled, ee_group[:, :2]
                    )

            # The point the cap is a radius around. XY is the goal slot the
            # curriculum measures against; Z is the height that instruction's
            # dense term pulls toward -- the move-to hover height, the grasp
            # point (object + the gripper hang), or the receptacle release
            # height (+ the same hang). NOT the goal object's own centre: for a
            # placement task those differ by the release height (0.10) plus the
            # hang, which is larger than every rung on the ladder, so measuring
            # the cap against the receptacle centre reports "the 3-D cap is
            # violated in 100% of worlds" for a reset that is behaving exactly
            # as designed.
            #
            # Computed unconditionally so it can be reported even when the Z
            # confinement is off, and hoisted out of that branch so there is one
            # definition rather than one per consumer. Pure arithmetic on
            # tensors already in hand: no generator draw, so the reset stream is
            # byte-identical to before this was exposed.
            grasp_z = (
                random_goal[:, 2] + float(self.pick_grasp_height_offset)
            )
            container_z = (
                reference[:, 2]
                + torch.where(
                    is_bowl,
                    torch.full_like(
                        reference[:, 2], float(self.bowl_release_height)
                    ),
                    torch.full_like(
                        reference[:, 2], float(self.plate_release_height)
                    ),
                )
                + float(self.pick_grasp_height_offset)
            )
            goal_z = torch.where(
                is_container,
                container_z,
                torch.where(
                    move_to_mask,
                    torch.full_like(grasp_z, float(self.move_to_approach_z)),
                    grasp_z,
                ),
            )
            curriculum_goal_group = torch.stack(
                (random_goal[:, 0], random_goal[:, 1], goal_z), dim=-1
            )

            if self.curriculum_cap_includes_z and any_curriculum:
                # Confine the start height so the cap bounds the 3-D distance the
                # reward actually measures, not just its XY projection. Without
                # this the Z spread alone can exceed the cap several times over.
                planar = torch.linalg.vector_norm(
                    ee_group[:, :2] - random_goal[:, :2], dim=-1
                )
                # Whatever of the cap the XY offset has not already consumed.
                z_allowance = (
                    (max_goal_distance.square() - planar.square())
                    .clamp_min(0.0)
                    .sqrt()
                )
                # The far rung gets its own, lower band -- see
                # placement_far_rung_z_bounds. Selected per group from that
                # group's own cap, so the rungs below it are untouched.
                far_rung = is_container & (
                    max_goal_distance >= float(self.placement_far_rung_min_cap)
                )
                band_low = torch.where(
                    far_rung,
                    torch.full_like(goal_z, self.placement_far_rung_z_bounds[0]),
                    torch.full_like(goal_z, self.workspace_z_bounds[0]),
                )
                band_high = torch.where(
                    far_rung,
                    torch.full_like(goal_z, self.placement_far_rung_z_bounds[1]),
                    torch.full_like(goal_z, self.workspace_z_bounds[1]),
                )
                # On the far rung the band is the START distribution, not a
                # clamp around the goal: the point is to begin low and carry up
                # to the receptacle, so the z_allowance window is not applied.
                low = torch.where(
                    far_rung,
                    band_low,
                    torch.maximum(goal_z - z_allowance, band_low),
                )
                high = torch.where(
                    far_rung,
                    band_high,
                    torch.minimum(goal_z + z_allowance, band_high),
                )
                # If the allowed band misses the workspace entirely, sit at the
                # reachable height closest to the goal rather than inverting the
                # clamp.
                fallback = torch.minimum(
                    torch.maximum(goal_z, band_low), band_high
                )
                confined = torch.where(
                    low <= high,
                    torch.minimum(torch.maximum(ee_group[:, 2], low), high),
                    fallback,
                )
                ee_group[:, 2] = torch.where(
                    curriculum_active, confined, ee_group[:, 2]
                )

        if self.random_workspace_gripper_start and math.isfinite(
            self.placement_caught_object_min_height
        ):
            ee_group[:, 2] = torch.where(
                held_group & is_container,
                ee_group[:, 2].clamp_min(
                    self.placement_caught_object_min_height
                    + self.pick_grasp_height_offset
                ),
                ee_group[:, 2],
            )

        if self.reach_annulus is not None:
            ee_group[:, :2] = self._project_into_reach(ee_group[:, :2])

        zone_half = torch.full((groups,), 0.015, device=self.device)
        relation_boundary = zone_half / random_direction.abs().amax(
            dim=-1
        ).clamp_min(1.0e-6)
        success_boundary = torch.where(
            is_relation,
            relation_boundary,
            torch.full((groups,), 0.03, device=self.device),
        )
        held_position = placement_goal.clone()
        held_position[:, :2] += random_direction * (
            success_boundary + travel_group
        )[:, None]
        held_container_height = reference[:, 2] + torch.where(
            is_bowl,
            torch.full((groups,), 0.10, device=self.device),
            torch.full((groups,), 0.045, device=self.device),
        )
        held_position[:, 2] = torch.where(
            is_container, held_container_height, held_position[:, 2]
        )
        zero_radius = torch.where(
            is_relation,
            torch.full((groups,), 0.00525, device=self.device),
            torch.full((groups,), 0.0105, device=self.device),
        )
        zero_position = placement_goal.clone()
        zero_position[:, :2] += random_direction * (
            torch.rand((groups,), generator=generator, device=self.device)
            * zero_radius
        )[:, None]
        held_position = torch.where(
            shell_zero[:, None], zero_position, held_position
        )

        grasp_distance = torch.where(
            shell_group == 5,
            0.120
            + torch.rand((groups,), generator=generator, device=self.device)
            * 0.025,
            0.160
            + torch.rand((groups,), generator=generator, device=self.device)
            * 0.040,
        )
        grasp_position = placement_goal.clone()
        grasp_position[:, :2] += random_direction * grasp_distance[:, None]
        grasp_position = torch.where(
            (shell_group >= 7)[:, None], target_position, grasp_position
        )
        placement_position = torch.where(
            grasp_learning[:, None], grasp_position, held_position
        )
        object_positions_group[:, 0] = torch.where(
            placement_task[:, None],
            placement_position,
            object_positions_group[:, 0],
        )

        caught_group = held_group
        # These offsets place an "already held" object relative to the gripper,
        # so they must be the finger-pad offset -- the same number the reward
        # uses. They were hard-coded 0.08 (the ee_platform offset), which spawned
        # the held object 7.25 cm BELOW the pads supposedly holding it: in free
        # space, so it fell and took the wrong-drop penalty on env step 1.
        grasp_offset = float(self.pick_grasp_height_offset)
        if self.random_workspace_gripper_start:
            random_caught_position = ee_group.clone()
            random_caught_position[:, 2] -= grasp_offset
            object_positions_group[:, 0] = torch.where(
                caught_group[:, None],
                random_caught_position,
                object_positions_group[:, 0],
            )
        # Pre-grasped pick_up starts. Sampled per group (one draw per row of
        # `groups`, broadcast to all group_size candidates further down), so the
        # eight candidates GRPO normalizes against each other always share a
        # stage.
        #
        # Deliberately AFTER the random_caught_position block: that path drops
        # the held object to wherever the end-effector already is, which for a
        # placement start is the point (the object travels with the gripper) but
        # for pick_up would spawn it in mid-air, above the desk, with a lift
        # baseline already paid. These groups instead leave the object on its
        # lattice point at support_surface_z + rest_height and bring the
        # end-effector DOWN to it, so `initial_target_positions` -- which is
        # `target_position`, captured before any placement repositioning -- stays
        # the rest position and the 5 cm success height still measures a real
        # lift off the desk.
        prelifted_fraction = (
            float(self.pick_up_prelifted_group_fraction)
            if allow_prelifted
            else 0.0
        )
        if prelifted_fraction > 0.0:
            prelifted_group = pick_up_task & (
                torch.rand((groups,), generator=generator, device=self.device)
                < prelifted_fraction
            )
        else:
            # Draw nothing when the stage is off, so the generator stream -- and
            # therefore every start this resetter produces -- is byte-identical
            # to the run before this knob existed.
            prelifted_group = torch.zeros_like(pick_up_task)
        aligned_fraction = (
            float(self.pick_up_aligned_group_fraction)
            if allow_prelifted
            else 0.0
        )
        if aligned_fraction > 0.0:
            # Drawn from the groups the pre-grasped stage did NOT take, so the
            # two fractions partition rather than overlap and neither silently
            # shrinks the other.
            aligned_group = (
                pick_up_task
                & ~prelifted_group
                & (
                    torch.rand(
                        (groups,), generator=generator, device=self.device
                    )
                    < aligned_fraction
                )
            )
        else:
            aligned_group = torch.zeros_like(pick_up_task)
        # From here on a pre-grasped start is just another caught start: it
        # takes the same end-effector-above-object pose, the same object yaw
        # aligned to the gripper, the same fitted (closed) opening, and the same
        # grasped/ever_grasped/physical_grasp seeding.
        caught_group = caught_group | prelifted_group
        # Stages 5-6, applied AFTER the caught paths so it cannot be overwritten
        # by them: object at its rest height on the desk, a sampled distance
        # from the receptacle, and the gripper hovering above it -- the state a
        # pick_up leaves behind, which is exactly what stage 5 has to continue
        # from. `uncaught_container` is disjoint from `caught_group` by
        # construction (held_group excludes it), so nothing here races.
        if bool(uncaught_container.any().item()) and self.placement_uncaught_object_at_cell:
            # target_position is the lattice cell at rest height, captured
            # before the placement paths moved slot 0 toward the receptacle.
            object_positions_group[:, 0] = torch.where(
                uncaught_container[:, None],
                target_position,
                object_positions_group[:, 0],
            )
            uncaught_ee = target_position.clone()
            uncaught_ee[:, 2] += grasp_offset + self.open_grasp_hover_height
            ee_group = torch.where(
                uncaught_container[:, None], uncaught_ee, ee_group
            )
        elif bool(uncaught_container.any().item()):
            grasp_span = float(self.placement_grasp_object_max_distance) - float(
                self.placement_grasp_object_min_distance
            )
            object_distance = float(
                self.placement_grasp_object_min_distance
            ) + torch.rand(
                (groups,), generator=generator, device=self.device
            ) * max(grasp_span, 0.0)
            uncaught_object = reference.clone()
            uncaught_object[:, :2] = (
                reference[:, :2] + random_direction * object_distance[:, None]
            )
            uncaught_object[:, 0] = uncaught_object[:, 0].clamp(
                self.workspace_x_bounds[0], self.workspace_x_bounds[1]
            )
            uncaught_object[:, 1] = uncaught_object[:, 1].clamp(
                self.workspace_y_bounds[0], self.workspace_y_bounds[1]
            )
            if self.reach_annulus is not None:
                uncaught_object[:, :2] = self._project_into_reach(
                    uncaught_object[:, :2]
                )
            uncaught_object[:, 2] = self.support_surface_z + rest_height[:, 0]
            object_positions_group[:, 0] = torch.where(
                uncaught_container[:, None],
                uncaught_object,
                object_positions_group[:, 0],
            )
            # The same clear open hover as aligned pickup starts.
            uncaught_ee = uncaught_object.clone()
            uncaught_ee[:, 2] += grasp_offset + self.open_grasp_hover_height
            ee_group = torch.where(
                uncaught_container[:, None], uncaught_ee, ee_group
            )

        caught_object_position = object_positions_group[:, 0].clone()
        caught_ee = caught_object_position.clone()
        caught_ee[:, 2] += grasp_offset
        ee_group = torch.where(caught_group[:, None], caught_ee, ee_group)
        grasp_pose = caught_object_position.clone()
        grasp_pose[:, 2] += grasp_offset + self.open_grasp_hover_height
        ee_group = torch.where(
            (grasp_learning & (shell_group == 5))[:, None],
            grasp_pose,
            ee_group,
        )
        # Aligned starts reuse the same pose the shell curriculum already uses
        # for this phase -- object XY, above the grasp height. Deliberately NOT
        # folded into caught_group: that path closes the gripper to the fitted
        # opening and seeds grasped/ever_grasped/physical_grasp, which would
        # hand over the very action this stage exists to train.
        ee_group = torch.where(aligned_group[:, None], grasp_pose, ee_group)
        approach_direction_angle = (
            torch.rand((groups,), generator=generator, device=self.device)
            * (2.0 * torch.pi)
        )
        approach_direction = torch.stack(
            (
                torch.cos(approach_direction_angle),
                torch.sin(approach_direction_angle),
            ),
            dim=-1,
        )
        approach_pose = grasp_pose.clone()
        approach_pose[:, :2] += approach_direction * (
            0.035
            + torch.rand((groups,), generator=generator, device=self.device)
            * 0.025
        )[:, None]
        approach_pose[:, 2] += (
            0.015
            + torch.rand((groups,), generator=generator, device=self.device)
            * 0.020
        )
        ee_group = torch.where(
            (grasp_learning & (shell_group == 6))[:, None],
            approach_pose,
            ee_group,
        )

        motion_baseline = object_positions_group[:, 0].clone()
        motion_baseline[:, :2] += baseline_direction * 0.06
        initial_target_group = torch.where(
            held_group[:, None], motion_baseline, initial_target_group
        )
        initial_target_group = torch.where(
            grasp_learning[:, None],
            object_positions_group[:, 0],
            initial_target_group,
        )
        # Move-to may now name a slot other than zero, so its motion baseline
        # must follow the actual target slot rather than slot 0.
        initial_target_group = torch.where(
            is_move_to_group[:, None],
            object_positions_group[group_rows, target_slot_group],
            initial_target_group,
        )
        yaw_low, yaw_high = self.ee_start_yaw_range
        if (yaw_low, yaw_high) == (-math.pi, math.pi):
            yaw_group = (
                torch.rand((groups,), generator=generator, device=self.device)
                * (2.0 * torch.pi)
                - torch.pi
            )
        else:
            yaw_group = yaw_low + torch.rand(
                (groups,), generator=generator, device=self.device
            ) * (yaw_high - yaw_low)

        object_positions = object_positions_group.repeat_interleave(
            group_size, dim=0
        )
        object_yaw = (
            torch.rand((groups, 4), generator=generator, device=self.device)
            * (2.0 * torch.pi)
            - torch.pi
        )
        object_yaw[:, 0] = torch.where(
            caught_group, yaw_group, object_yaw[:, 0]
        )
        object_quat_group = torch.zeros(
            (groups, 4, 4), dtype=torch.float32, device=self.device
        )
        object_quat_group[..., 0] = torch.cos(0.5 * object_yaw)
        object_quat_group[..., 3] = torch.sin(0.5 * object_yaw)
        object_quaternions = object_quat_group.repeat_interleave(
            group_size, dim=0
        )
        self.backend.set_free_body_poses(
            self.backend.object_body_ids,
            object_positions,
            object_quaternions,
        )
        self.backend.set_end_effector_poses(
            ee_group.repeat_interleave(group_size, dim=0),
            yaw_group.repeat_interleave(group_size, dim=0),
        )

        fitted = torch.tensor(
            _FITTED_GRIPPER, dtype=torch.float32, device=self.device
        ).index_select(0, target_catalog)
        opening_group = torch.where(
            is_push,
            torch.zeros_like(fitted),
            torch.where(
                caught_group,
                (fitted - CAUGHT_START_GRIP_SQUEEZE).clamp(0.0, 1.0),
                torch.ones_like(fitted),
            ),
        )
        self.backend.set_gripper_openings(
            opening_group.repeat_interleave(group_size, dim=0)
        )
        self.backend.set_free_body_poses(
            self.backend.object_body_ids,
            object_positions,
            object_quaternions,
        )

        # WidowX checks the ACTUAL device contacts after the final teleport.
        # This also repairs near-object random pickup starts, not just the
        # explicitly aligned starts. Caught starts intentionally have contact.
        penetration = getattr(self.backend, "grasp_start_penetration", None)
        if self.contact_based_grasp and penetration is not None:
            empty_grasp = (pick_up_task | uncaught_container) & ~caught_group
            world_slots = target_slot_group.repeat_interleave(group_size)
            for attempt in range(7):
                depth = penetration(world_slots).reshape(groups, group_size).amax(dim=1)
                blocked = empty_grasp & (depth > 0.001)
                if not bool(blocked.any().item()):
                    break
                if attempt == 6:
                    raise RuntimeError("Cannot create a collision-free open WidowX grasp start within controller bounds.")
                ee_group[:, 2] += blocked.to(ee_group.dtype) * 0.01
                self.backend.set_end_effector_poses(
                    ee_group.repeat_interleave(group_size, dim=0),
                    yaw_group.repeat_interleave(group_size, dim=0),
                )

        texture_group = torch.randint(
            0, 7, (groups,), generator=generator, device=self.device
        )
        background_group = 0.65 + torch.rand(
            (groups, 4), generator=generator, device=self.device
        ) * 0.30
        background_group[:, 3] = 1.0
        shade_group = 0.55 + torch.rand(
            (groups,), generator=generator, device=self.device
        ) * 0.45
        self.backend.set_visual_variants(
            texture_group.repeat_interleave(group_size),
            background_group.repeat_interleave(group_size, dim=0),
            shade_group.repeat_interleave(group_size),
        )
        base_worlds = torch.arange(
            0, worlds, group_size, dtype=torch.int64, device=self.device
        )
        self.backend.broadcast_group_state(base_worlds)

        task_ids = task_group.repeat_interleave(group_size)
        target_slots = target_slot_group.repeat_interleave(group_size)
        reference_slots = reference_slot_group.repeat_interleave(group_size)
        second_reference_slots = second_reference_slot_group.repeat_interleave(
            group_size
        )
        caught = caught_group.repeat_interleave(group_size)
        initial_target = initial_target_group.repeat_interleave(group_size, dim=0)
        release_group = torch.maximum(
            torch.full_like(fitted, 0.55), (fitted + 0.04).clamp(max=1.0)
        )
        task_state = BatchedTaskState(
            contact_based_grasp=self.contact_based_grasp,
            instruction_ids=task_ids,
            target_slots=target_slots,
            reference_slots=reference_slots,
            second_reference_slots=second_reference_slots,
            initial_target_positions=initial_target,
            ever_grasped=caught.clone(),
            grasped=caught.clone(),
            step_count=torch.zeros(
                (worlds,), dtype=torch.int64, device=self.device
            ),
            release_threshold=release_group.repeat_interleave(group_size),
            support_surface_z=torch.full(
                (worlds,),
                self.support_surface_z,
                dtype=torch.float32,
                device=self.device,
            ),
            target_rest_height=(
                rest_height.repeat_interleave(group_size, dim=0)[
                    torch.arange(
                        worlds, dtype=torch.int64, device=self.device
                    ),
                    target_slots,
                ]
            ),
            # Starts at zero even for pre-grasped worlds: they hold the object
            # at its REST height, so nothing has been lifted yet and the 5 cm
            # still has to be earned.
            peak_lift=torch.zeros(
                (worlds,), dtype=torch.float32, device=self.device
            ),
            # NaN means "has not released yet". Zero would be a real clearance
            # -- the object level with the receptacle centre -- and would read
            # as a perfect placement to the release-height gate.
            release_clearance=torch.full(
                (worlds,),
                float("nan"),
                dtype=torch.float32,
                device=self.device,
            ),
        )
        target_catalog_names = [
            ACTIVE_CDPR_CATALOGS[index]
            for index in target_catalog.detach().cpu().tolist()
        ]
        instruction_group: list[str] = []
        for index, task_id in enumerate(task_group.detach().cpu().tolist()):
            name = ACTIVE_INSTRUCTION_TYPES[task_id]
            target_name = OBJECT_VARIANTS[target_catalog_names[index]].label
            if name == "move_to_object":
                text = f"move to {target_name}"
            elif name == "push_left":
                text = f"push {target_name} left"
            elif name == "push_right":
                text = f"push {target_name} right"
            elif name == "put_into_bowl":
                text = f"put {target_name} into bowl"
            elif name == "put_into_plate":
                text = f"put {target_name} on the plate"
            elif name == "pick_up":
                text = f"pick up {target_name}"
            elif name == "move_left_of_object":
                text = f"move {target_name} left of the reference object"
            elif name == "move_right_of_object":
                text = f"move {target_name} right of the reference object"
            else:
                text = f"move {target_name} between the two reference objects"
            instruction_group.append(text)
        instructions = tuple(
            text
            for text in instruction_group
            for _ in range(group_size)
        )
        reset_low_dim = self.backend.low_dim_observations()
        world_rows = torch.arange(
            worlds, dtype=torch.int64, device=self.device
        )
        target_position_reset = reset_low_dim.object_positions[
            world_rows, target_slots
        ]
        target_quaternion_reset = reset_low_dim.object_quaternions[
            world_rows, target_slots
        ]
        previous_relative_position = (
            target_position_reset - reset_low_dim.ee_position
        )
        previous_relative_quaternion = _relative_quaternion(
            reset_low_dim.ee_quaternion, target_quaternion_reset
        )
        target_rest_height = (
            rest_height.repeat_interleave(group_size, dim=0)[
                world_rows, target_slots
            ]
        )
        return BatchedReset(
            instructions=instructions,
            task_state=task_state,
            group_instruction_ids=task_group,
            group_shell_ids=shell_group,
            horizons=horizon_group.repeat_interleave(group_size),
            physical_grasp=caught.clone(),
            grasp_eligible=(placement_task | pick_up_task).repeat_interleave(
                group_size
            ),
            # Seeded to the persistence threshold on caught starts, NOT to zero.
            # This reset also seeds physical_grasp=True, and _update_physical_grasp
            # recomputes it from `bilateral_contact_steps >= _GRASP_PERSISTENCE_STEPS`
            # -- so with a zero counter a start that is genuinely holding the
            # object reads grasped=False for its first two env steps. On a
            # placement episode, where target_has_settled is already true at the
            # carried hover height, that is exactly enough for wrong_place_settled
            # to fire on env step 1 of 64, with 46 N on one pad and 22 N on the
            # other. Measured 2026-08-09; see docs/reports/campaign/CDPR_PLACEMENT_PHASE2_PREFLIGHT_REPORT.md.
            #
            # The counter is only ever a floor: the first _update_physical_grasp
            # resets it to zero for any world whose pads are NOT actually loaded,
            # so this cannot manufacture a grasp that the physics does not
            # support. It only stops the detector from denying one it does.
            bilateral_contact_steps=torch.where(
                caught,
                torch.full(
                    (worlds,),
                    int(_GRASP_PERSISTENCE_STEPS),
                    dtype=torch.int64,
                    device=self.device,
                ),
                torch.zeros((worlds,), dtype=torch.int64, device=self.device),
            ),
            previous_relative_position=previous_relative_position,
            previous_relative_quaternion=previous_relative_quaternion,
            target_rest_height=target_rest_height,
            group_ids=group_ids.repeat_interleave(group_size),
            group_target_catalog_ids=target_catalog,
            prelifted=prelifted_group.repeat_interleave(group_size),
            aligned=aligned_group.repeat_interleave(group_size),
            curriculum_goal_xyz=(
                None
                if curriculum_goal_group is None
                else curriculum_goal_group.repeat_interleave(group_size, dim=0)
            ),
        )


# --------------------------------------------------------------------------
# Full-task scene reset
# --------------------------------------------------------------------------

# The XML park poses the object slots return to when they are disabled: far
# outside the desk and every camera frustum, with their collision geoms already
# switched off. Restated here rather than re-derived so the full-task route
# disables an unused slot exactly the way the GRPO reset does.
_PARKED_SLOT_POSITIONS = (
    (-4.0, -4.0, 4.0),
    (-4.0, 4.0, 4.0),
    (4.0, -4.0, 4.0),
    (4.0, 4.0, 4.0),
)


class FullTaskSceneResetter:
    """Reset a batch from an explicit scene manifest and nothing else.

    This is the "explicit full-task reset route" of the three-stage design, and
    it exists because every existing route is owned by something that must not
    own a demonstration bank.

    ``BatchedReverseFrontierResetter.reset`` reads the approach cap, the shell
    and the caught fraction out of the restored curriculum, so a scene would be
    a function of whichever checkpoint happened to be loaded -- and three
    teachers would then disagree about the geometry of one episode. Its
    container branch additionally OVERWRITES the end-effector XY with the
    object's, one centimetre above the grasp point, so a container episode has
    no approach at all. That branch is correct for the phase-5/6 curriculum and
    fatal here: the whole point of a full ``put_into`` demonstration is that it
    starts with the gripper away from the object.

    Nothing about GRPO collection changes. This class is additive, it is
    selected explicitly by the staged recorder, and ``BatchedReset`` comes out
    the other side in exactly the shape every existing consumer expects -- so
    the production predicate, the physical-grasp detector and the observation
    builder are the same code on this path as on the training path.

    The batch is FLAT: one scene per world, no groups, no broadcast. GRPO's
    group structure exists so eight candidates can be compared against one
    start; a demonstration collector wants as many distinct starts as it has
    worlds.
    """

    def __init__(
        self,
        *,
        backend: Any,
        worlds_per_rank: int,
        support_surface_z: float = 0.15,
        task_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.backend = backend
        self.worlds_per_rank = int(worlds_per_rank)
        self.support_surface_z = float(support_surface_z)
        self.torch = backend.torch
        self.device = backend.device
        metadata = dict(task_metadata or {})
        self.pick_grasp_height_offset = float(
            metadata.get("pick_grasp_height_offset", 0.0075)
        )
        # Instruction-scoped state the production predicate reads. Taken from
        # the run config's metadata so the demonstration bank and the training
        # runs share one definition of success.
        self.plate_radius = float(metadata.get("put_plate_xy_tolerance", 0.091))
        self.bowl_radius = float(metadata.get("put_bowl_xy_tolerance", 0.057))

    def reset(
        self,
        scenes: Sequence[Any],
        *,
        instruction_ids: Sequence[int],
        instruction_texts: Sequence[str],
        horizons: Sequence[int],
    ) -> BatchedReset:
        """Realize one scene per world and return the FINAL-task reset.

        ``instruction_ids`` and ``instruction_texts`` are the episode's final
        goal -- ``put_into_plate`` / ``put_into_bowl`` -- from env step zero.
        The persistent observer has to be the placement one: a native reach or
        pickup success is an event inside the episode, not the episode's
        verdict, and a task state that starts as ``move_to_object`` and is
        rewritten at a handoff would lose the grasp history and the lift datum
        that the placement predicate depends on.
        """

        torch = self.torch
        worlds = self.worlds_per_rank
        if len(scenes) != worlds:
            raise ValueError(
                f"{len(scenes)} scenes for {worlds} worlds. The full-task "
                "route places exactly one scene per world; pad the batch "
                "explicitly rather than repeating a scene by accident."
            )
        if not (len(instruction_ids) == len(instruction_texts) == worlds):
            raise ValueError("One instruction id and text is required per world.")

        catalogs = torch.tensor(
            [scene.catalog_ids() for scene in scenes],
            dtype=torch.int64,
            device=self.device,
        )
        positions = torch.tensor(
            [_scene_slot_positions(scene) for scene in scenes],
            dtype=torch.float32,
            device=self.device,
        )
        yaws = torch.tensor(
            [_scene_slot_yaws(scene) for scene in scenes],
            dtype=torch.float32,
            device=self.device,
        )
        quaternions = torch.zeros(
            (worlds, 4, 4), dtype=torch.float32, device=self.device
        )
        quaternions[..., 0] = torch.cos(0.5 * yaws)
        quaternions[..., 3] = torch.sin(0.5 * yaws)
        ee_positions = torch.tensor(
            [list(scene.ee_xyz) for scene in scenes],
            dtype=torch.float32,
            device=self.device,
        )
        ee_yaw = torch.tensor(
            [float(scene.ee_yaw) for scene in scenes],
            dtype=torch.float32,
            device=self.device,
        )
        openings = torch.tensor(
            [float(scene.gripper_opening) for scene in scenes],
            dtype=torch.float32,
            device=self.device,
        )

        all_worlds = torch.arange(
            worlds, dtype=torch.int64, device=self.device
        )
        self.backend.reset_worlds(all_worlds)
        self.backend.set_object_catalogs(catalogs)
        self.backend.set_free_body_poses(
            self.backend.object_body_ids, positions, quaternions
        )
        self.backend.set_end_effector_poses(ee_positions, ee_yaw)
        self.backend.set_gripper_openings(openings)
        # Twice, exactly as the GRPO reset does: `set_end_effector_poses` runs
        # its own settle loop and `mjw.forward`, which can nudge a free body
        # that the gripper was placed on top of.
        self.backend.set_free_body_poses(
            self.backend.object_body_ids, positions, quaternions
        )
        self.backend.set_visual_variants(
            torch.tensor(
                [int(scene.texture_id) for scene in scenes],
                dtype=torch.int64,
                device=self.device,
            ),
            torch.tensor(
                [list(scene.background_rgba) for scene in scenes],
                dtype=torch.float32,
                device=self.device,
            ),
            torch.tensor(
                [float(scene.shade) for scene in scenes],
                dtype=torch.float32,
                device=self.device,
            ),
        )

        task_ids = torch.tensor(
            [int(value) for value in instruction_ids],
            dtype=torch.int64,
            device=self.device,
        )
        target_slots = torch.zeros(
            (worlds,), dtype=torch.int64, device=self.device
        )
        reference_slots = torch.ones(
            (worlds,), dtype=torch.int64, device=self.device
        )
        second_reference_slots = torch.full(
            (worlds,), -1, dtype=torch.int64, device=self.device
        )

        # The lift datum comes from the SETTLED pre-action pose, read back off
        # the plant, not from the manifest's nominal rest height and not from
        # any pre-relocation value. Composed recordings have already been
        # corrupted once by a stale `initial_target_positions`: the placement
        # reset moved the object and left the datum behind, so the 5 cm lift
        # test measured against a position the object had never occupied.
        low_dim = self.backend.low_dim_observations()
        world_rows = torch.arange(
            worlds, dtype=torch.int64, device=self.device
        )
        settled_target = low_dim.object_positions[world_rows, target_slots]
        rest_heights = torch.tensor(
            [
                OBJECT_VARIANTS[scene.target.catalog].rest_height
                for scene in scenes
            ],
            dtype=torch.float32,
            device=self.device,
        )
        fitted = torch.tensor(
            [
                OBJECT_VARIANTS[scene.target.catalog].fitted_gripper_opening
                for scene in scenes
            ],
            dtype=torch.float32,
            device=self.device,
        )
        release_threshold = torch.maximum(
            torch.full_like(fitted, 0.55), (fitted + 0.04).clamp(max=1.0)
        )

        task_state = BatchedTaskState(
            contact_based_grasp=(getattr(self.backend, "embodiment", ACTIVE_EMBODIMENT) == "widowx200"),
            instruction_ids=task_ids,
            target_slots=target_slots,
            reference_slots=reference_slots,
            second_reference_slots=second_reference_slots,
            initial_target_positions=settled_target.clone(),
            # Empty hand, no grasp history: this is the whole premise of the
            # bank and it is asserted rather than assumed by the caller.
            ever_grasped=torch.zeros(
                (worlds,), dtype=torch.bool, device=self.device
            ),
            grasped=torch.zeros(
                (worlds,), dtype=torch.bool, device=self.device
            ),
            step_count=torch.zeros(
                (worlds,), dtype=torch.int64, device=self.device
            ),
            release_threshold=release_threshold,
            support_surface_z=torch.full(
                (worlds,),
                self.support_surface_z,
                dtype=torch.float32,
                device=self.device,
            ),
            target_rest_height=rest_heights,
            peak_lift=torch.zeros(
                (worlds,), dtype=torch.float32, device=self.device
            ),
            release_clearance=torch.full(
                (worlds,),
                float("nan"),
                dtype=torch.float32,
                device=self.device,
            ),
        )

        target_quaternion = low_dim.object_quaternions[world_rows, target_slots]
        return BatchedReset(
            instructions=tuple(str(text) for text in instruction_texts),
            task_state=task_state,
            group_instruction_ids=task_ids.clone(),
            group_shell_ids=torch.zeros(
                (worlds,), dtype=torch.int64, device=self.device
            ),
            horizons=torch.tensor(
                [int(value) for value in horizons],
                dtype=torch.int64,
                device=self.device,
            ),
            physical_grasp=torch.zeros(
                (worlds,), dtype=torch.bool, device=self.device
            ),
            # Every world is grasp-eligible: the episode's job is to pick the
            # object up.
            grasp_eligible=torch.ones(
                (worlds,), dtype=torch.bool, device=self.device
            ),
            bilateral_contact_steps=torch.zeros(
                (worlds,), dtype=torch.int64, device=self.device
            ),
            previous_relative_position=settled_target - low_dim.ee_position,
            previous_relative_quaternion=_relative_quaternion(
                low_dim.ee_quaternion, target_quaternion
            ),
            target_rest_height=rest_heights.clone(),
            group_ids=world_rows.clone(),
            group_target_catalog_ids=torch.tensor(
                [
                    int(CATALOG_TO_ID[scene.target.catalog])
                    for scene in scenes
                ],
                dtype=torch.int64,
                device=self.device,
            ),
            prelifted=torch.zeros(
                (worlds,), dtype=torch.bool, device=self.device
            ),
            aligned=torch.zeros(
                (worlds,), dtype=torch.bool, device=self.device
            ),
            curriculum_goal_xyz=None,
        )


def grouped_full_task_scenes(
    scenes: Sequence[Any],
    *,
    groups: int,
    rank: int,
    update_index: int,
    round_index: int,
    base_seed: int,
) -> list[Any]:
    """The scene each GRPO group of one rank starts from.

    A pure function of the split, so tools can reconstruct a run's validation
    panel without a simulator. ``scenes`` is sorted by ``scene_index`` here,
    exactly as ``GroupedFullTaskSceneResetter`` sorts it.
    """

    ordered = tuple(sorted(scenes, key=lambda item: item.scene_index))
    groups = int(groups)
    rank = int(rank)
    # Ranks receive disjoint consecutive windows; rounds and updates advance
    # over the split without consulting checkpoint curriculum state.
    start = (
        rank * groups
        + int(round_index) * groups * 1_009
        + int(update_index) * groups * 1_000_003
        + int(base_seed)
    ) % len(ordered)
    by_destination = {
        name: tuple(scene for scene in ordered if scene.destination == name)
        for name in ("plate", "bowl")
    }
    available = [items for items in by_destination.values() if items]
    if not available:
        raise ValueError("Full-task scenes must have plate or bowl destinations.")
    # Alternate destinations, including across ranks for one-group ranks.
    # Within each destination keep deterministic advancing scene windows.
    return [available[(rank * groups + group) % len(available)][
        (start + group // len(available)) % len(available[(rank * groups + group) % len(available)])
    ] for group in range(groups)]


class GroupedFullTaskSceneResetter:
    """GRPO resetter for manifest-backed, end-to-end ``put_into`` episodes.

    One verified manifest scene is selected per group and repeated for every
    candidate. For pickup-focused training, each group starts at pad contact or
    with a settled grip. The instruction stays the final placement instruction.
    """

    def __init__(
        self,
        *,
        backend: Any,
        layout: RankLocalGroupLayout,
        scenes: Sequence[Any],
        horizon_decisions: int,
        base_seed: int,
        rank: int,
        support_surface_z: float = 0.15,
        task_metadata: Mapping[str, Any] | None = None,
        hold_lift_starts: bool = False,
    ) -> None:
        if not scenes:
            raise ValueError("The full-task GRPO scene split is empty.")
        self.backend = backend
        self.layout = layout
        self.scenes = tuple(sorted(scenes, key=lambda item: item.scene_index))
        self.horizon_decisions = max(1, int(horizon_decisions))
        self.base_seed = int(base_seed)
        self.rank = int(rank)
        self.hold_lift_starts = bool(hold_lift_starts)
        if self.hold_lift_starts and any(
            scene.target.catalog != "robocasa_apple" or scene.destination != "plate"
            for scene in self.scenes
        ):
            raise ValueError("Contact/held resets are calibrated for apple-to-plate scenes.")
        self.torch = backend.torch
        self.device = backend.device
        self._flat = FullTaskSceneResetter(
            backend=backend,
            worlds_per_rank=int(layout.worlds_per_rank),
            support_surface_z=support_surface_z,
            task_metadata=task_metadata,
        )
        # Collector compatibility. These curricula do not own manifest starts.
        self.reset_on_drift = False
        self.scene_object_bounds = (4, 4)
        self.scene_object_range = (4, 4)

    def set_random_start_max_goal_distance(self, _value: Any) -> None:
        return None

    def set_caught_container_fraction(self, _value: Any) -> None:
        return None

    def set_prelifted_group_fraction(self, _value: Any) -> None:
        return None

    def set_scene_object_range(self, low: int, high: int) -> None:
        del low, high  # A manifest's verified topology is immutable.

    def _group_scenes(self, update_index: int, round_index: int) -> list[Any]:
        return grouped_full_task_scenes(
            self.scenes,
            groups=int(self.layout.groups_per_rank),
            rank=self.rank,
            update_index=update_index,
            round_index=round_index,
            base_seed=self.base_seed,
        )

    def reset(
        self,
        *,
        update_index: int,
        round_index: int,
        allow_prelifted: bool = False,
        force_uncaught_container: bool = False,
    ) -> BatchedReset:
        if allow_prelifted:
            raise ValueError("Full-task manifest episodes cannot start prelifted.")
        group_scenes = self._group_scenes(update_index, round_index)
        group_size = int(self.layout.group_size)
        held_starts = None
        if self.hold_lift_starts and not force_uncaught_container:
            group_rows = self.torch.arange(len(group_scenes), device=self.device)
            held_groups = (group_rows + self.rank + update_index + round_index) % 2 == 1
            fitted = OBJECT_VARIANTS["robocasa_apple"].fitted_gripper_opening
            # A small preload keeps the first pad contact through settling.
            contact_opening = fitted - 0.01
            held_opening = fitted - CAUGHT_START_GRIP_SQUEEZE
            group_scenes = [
                replace(
                    scene,
                    ee_xyz=(*scene.target.xy, scene.target.z + self._flat.pick_grasp_height_offset),
                    gripper_opening=held_opening if held else contact_opening,
                )
                for scene, held in zip(group_scenes, held_groups.tolist())
            ]
            held_starts = held_groups.repeat_interleave(group_size)
        scenes = [scene for scene in group_scenes for _ in range(group_size)]
        instruction_ids = [
            destination_instruction_id(scene.destination) for scene in scenes
        ]
        instruction_texts = [
            student_instruction_text(
                object_label(scene.target.catalog), scene.destination
            )
            for scene in scenes
        ]
        reset = self._flat.reset(
            scenes,
            instruction_ids=instruction_ids,
            instruction_texts=instruction_texts,
            horizons=[self.horizon_decisions] * len(scenes),
        )
        if held_starts is not None:
            # Let the pads seat against the free-body apple before the policy
            # receives its first observation. These are unscored reset steps.
            zero_actions = self.torch.zeros((len(scenes), 5), device=self.device)
            for _ in range(4):
                self.backend.step(zero_actions, reset.grasp_eligible)
        group_rows = self.torch.arange(
            int(self.layout.groups_per_rank),
            dtype=self.torch.int64,
            device=self.device,
        )
        # The manifest entries are repeated nominally, but settling free bodies
        # independently can leave candidates microscopically different. Copy
        # candidate zero's complete physical state across its group, exactly as
        # the production GRPO resetter does, then rebuild the pose-dependent
        # observer datum from the broadcast state.
        base_worlds = group_rows * group_size
        self.backend.broadcast_group_state(base_worlds)
        low_dim = self.backend.low_dim_observations()
        world_rows = self.torch.arange(
            int(self.layout.worlds_per_rank),
            dtype=self.torch.int64,
            device=self.device,
        )
        settled_target = gather_world_slots(
            low_dim.object_positions, reset.task_state.target_slots
        )
        reset.task_state.initial_target_positions.copy_(settled_target)
        if held_starts is not None:
            contacts = self.backend.finger_object_contact_metrics(reset.task_state.target_slots)
            left_loaded = contacts.left_normal_force >= _GRASP_MIN_PAD_FORCE_N
            right_loaded = contacts.right_normal_force >= _GRASP_MIN_PAD_FORCE_N
            loaded = (
                contacts.bilateral_contact & left_loaded & right_loaded
                & (low_dim.gripper_opening < reset.task_state.release_threshold)
            )
            on_table = (
                settled_target[:, 2] - reset.task_state.support_surface_z
                - reset.target_rest_height
            ).abs() < _GRASP_MIN_LIFT_M
            touching = contacts.bilateral_contact | left_loaded | right_loaded
            valid_start = self.torch.where(held_starts, loaded, touching) & on_table
            if not bool(valid_start.all().item()):
                invalid_contact = int((~valid_start & ~held_starts).sum().item())
                invalid_held = int((~valid_start & held_starts).sum().item())
                raise RuntimeError(
                    f"Invalid lab reset on the tabletop: contact={invalid_contact}, held={invalid_held}."
                )
            reset.physical_grasp.copy_(held_starts)
            reset.task_state.grasped.copy_(held_starts)
            reset.task_state.ever_grasped.copy_(held_starts)
            reset.bilateral_contact_steps.copy_(held_starts.to(self.torch.int64) * _GRASP_PERSISTENCE_STEPS)
        target_quaternion = low_dim.object_quaternions[
            world_rows, reset.task_state.target_slots
        ]
        reset.previous_relative_position.copy_(
            settled_target - low_dim.ee_position
        )
        reset.previous_relative_quaternion.copy_(
            _relative_quaternion(low_dim.ee_quaternion, target_quaternion)
        )
        return BatchedReset(
            instructions=reset.instructions,
            task_state=reset.task_state,
            group_instruction_ids=reset.task_state.instruction_ids[
                ::group_size
            ].clone(),
            group_shell_ids=self.torch.full_like(group_rows, -1),
            horizons=reset.horizons,
            physical_grasp=reset.physical_grasp,
            grasp_eligible=reset.grasp_eligible,
            bilateral_contact_steps=reset.bilateral_contact_steps,
            previous_relative_position=reset.previous_relative_position,
            previous_relative_quaternion=reset.previous_relative_quaternion,
            target_rest_height=reset.target_rest_height,
            group_ids=group_rows.repeat_interleave(group_size),
            group_target_catalog_ids=reset.group_target_catalog_ids[
                ::group_size
            ].clone(),
            prelifted=held_starts if held_starts is not None else reset.prelifted,
            aligned=reset.aligned,
            curriculum_goal_xyz=None,
        )


def _scene_slot_positions(scene: Any) -> list[list[float]]:
    """Per-slot XYZ, with unused slots at their XML park poses."""

    rows = [list(pose) for pose in _PARKED_SLOT_POSITIONS]
    for entry in scene.objects:
        rows[entry.slot] = [float(entry.xy[0]), float(entry.xy[1]), float(entry.z)]
    return rows


def _scene_slot_yaws(scene: Any) -> list[float]:
    yaws = [0.0, 0.0, 0.0, 0.0]
    for entry in scene.objects:
        yaws[entry.slot] = float(entry.yaw)
    return yaws


@dataclass(frozen=True)
class CollectorRound:
    records: dict[str, Any]
    loss_mask: Any
    candidate_rewards: Any
    candidate_success: Any
    group_instruction_ids: Any
    group_shell_ids: Any
    metrics: dict[str, float]
    # Per-group mask of the pre-grasped starts. The approach curriculum's gate
    # is a pass rate, and a pre-grasped episode performs no approach at all, so
    # it has to be excluded from that rate or the cap promotes on evidence about
    # a different task.
    group_prelifted: Any | None = None
    # Per-group mask of the starts that performed NO approach -- pre-grasped and
    # aligned alike. This is what the approach curriculum's pass rate must
    # exclude; group_prelifted stays the "started holding" mask that the
    # post-grasp diagnostics split on. Folding the two together would make the
    # lift diagnostics move with the aligned fraction knob.
    group_skips_approach: Any | None = None
    # Per-candidate "this world earned a grasp at some point", shaped like
    # candidate_success. The approach curriculum promotes on this rather than on
    # full-task success: its question is whether the policy can REACH an object
    # from the current start distance, and success also requires the lift, which
    # is a separate skill with its own curriculum. Measured on step_7505256,
    # conversion from grasp to success is ~0.6 and is governed by the remaining
    # rollout budget, so gating the approach on success made the cap wait on a
    # skill the approach cannot influence.
    candidate_ever_grasped: Any | None = None
    # Per-group "this container start was handed its grasp".
    #
    # What separates the caught carry from the composed grasp-carry-release,
    # and therefore what the approach gate has to be able to exclude while the
    # caught-fraction curriculum is annealing. Taken from the reset rather than
    # from the episode, because it is a property of the START.
    group_caught_start: Any | None = None
    # Per-group "this group carried gradient on at least one return stream".
    #
    # The unit dynamic sampling has to count. `loss_mask` counts RECORDS, and a
    # record target is satisfied by round 0 for any horizon worth running --
    # 512 worlds x up to 128 records each is ~65k against a 1024 target -- so a
    # loop that refills on records never refills. Groups are also the quantity
    # the arithmetic is about: a binary reward gives gradient only where a group
    # holds both a success and a failure, which at p=0.0147 is 11% of groups.
    usable_groups: Any | None = None
    # Capped decision-0 subsample of SmolVLA inputs for the LoRA grad-through-VLA
    # update (None unless the collector was asked to store it).
    vla_records: dict[str, Any] | None = None


@dataclass(frozen=True)
class ValidationRound:
    candidate_rewards: Any
    candidate_success: Any
    final_xy_distance: Any
    # Terminal and minimum end-effector height, per episode. final_xy_distance
    # cannot separate "flew to the ceiling and stayed" from "descended, missed,
    # then left"; these can, and the distinction decides whether the approach
    # failure is the prior's +Z bias or a servoing failure at height.
    final_ee_z: Any
    min_ee_z: Any
    group_target_catalog_ids: Any
    group_shell_ids: Any
    metrics: dict[str, float]
    # Which instruction each group ran. A run that mixes instructions of very
    # different difficulty (pick_up vs. the pre-grasped placement tasks) reports
    # a single blended success_rate that the easy tasks dominate, so a task stuck
    # at zero stays invisible. None keeps the aggregate-only behaviour.
    group_instruction_ids: Any | None = None


class RankLocalMJWarpGRPOCollector:
    def __init__(
        self,
        *,
        backend: Any,
        smolvla_runtime: Any,
        trainer: Any,
        resetter: BatchedReverseFrontierResetter,
        layout: RankLocalGroupLayout,
        actions_per_policy_decision: int = 4,
        smolvla_microbatch_size: int = 0,
        normalize_advantage: bool = True,
        advantage_clip_abs: float = 6.0,
        dynamic_min_pass_rate: float = 0.10,
        dynamic_max_pass_rate: float = 0.90,
        dynamic_sampling: bool = True,
        group_selection: str = "uniform",
        move_to_distance_reward: BatchedMoveToDistanceReward | None = None,
        catch_release_dense_reward: (
            BatchedCatchReleaseDenseReward | None
        ) = None,
        include_relative_target: bool = False,
        vision_feature_dim: int = 0,
        store_vla_records: bool = False,
        vla_update_max_records: int = 128,
        episode_offset_after_grasp: bool = False,
        split_credit_at_grasp: bool = False,
        three_stage_sparse_credit: bool = False,
        three_stage_approach_distance_m: float = 0.03,
        three_stage_approach_min_opening: float = 0.90,
        three_stage_approach_max_object_displacement_m: float = 0.01,
        three_stage_lift_height_m: float = 0.05,
        three_stage_lift_hold_steps: int = 1,
        three_stage_full_task_bonus: float = 0.0,
        three_stage_full_task_bonus_achieved_negative_scale: float = 1.0,
        min_group_reward_std: float = 0.0,
        profile: bool = False,
        camera_dropout_per_view: float = 0.0,
    ) -> None:
        layout.validate()
        self.active_only_inference = False  # opt-in bounded demonstration pilot
        self.backend = backend
        self.runtime = smolvla_runtime
        self.trainer = trainer
        self.resetter = resetter
        self.layout = layout
        self.camera_dropout_per_view = float(camera_dropout_per_view)
        if not 0.0 <= self.camera_dropout_per_view < 0.5:
            raise ValueError("Per-view camera dropout must be in [0, 0.5).")
        self.include_relative_target = bool(include_relative_target)
        # Apply the per-episode exploration offset only once the world holds the
        # object, so it cannot perturb the approach. See the gate in
        # collect_round for the measurement that motivates it.
        self.episode_offset_after_grasp = bool(episode_offset_after_grasp)
        # Score the approach on whether it reached a grasp, and the lift on the
        # terminal reward, instead of giving every step of an episode the same
        # scalar. See the two-advantage block in collect_round.
        self.split_credit_at_grasp = bool(split_credit_at_grasp)
        self.three_stage_sparse_credit = bool(three_stage_sparse_credit)
        if self.split_credit_at_grasp and self.three_stage_sparse_credit:
            raise ValueError(
                "--split-credit-at-grasp and --three-stage-sparse-credit are "
                "alternative credit schemes; enable only one."
            )
        self.three_stage_approach_distance_m = float(
            three_stage_approach_distance_m
        )
        self.three_stage_approach_min_opening = float(
            three_stage_approach_min_opening
        )
        self.three_stage_approach_max_object_displacement_m = float(
            three_stage_approach_max_object_displacement_m
        )
        self.three_stage_lift_height_m = float(three_stage_lift_height_m)
        self.three_stage_lift_hold_steps = int(three_stage_lift_hold_steps)
        self.three_stage_full_task_bonus = float(three_stage_full_task_bonus)
        if self.three_stage_full_task_bonus < 0.0:
            raise ValueError("three_stage_full_task_bonus must be nonnegative.")
        self.three_stage_full_task_bonus_achieved_negative_scale = float(
            three_stage_full_task_bonus_achieved_negative_scale
        )
        if not 0.0 <= self.three_stage_full_task_bonus_achieved_negative_scale <= 1.0:
            raise ValueError(
                "three_stage_full_task_bonus_achieved_negative_scale must be in [0, 1]."
            )
        # Drop groups whose eight candidates scored within this of each other.
        #
        # The advantage is the centred reward divided by the group std floored
        # at 1e-6, so a group that separated nothing contributes gradients of
        # the same magnitude as one that separated a success from a failure --
        # clipped at advantage_clip_abs, which is 6.0. Measured over the 10M
        # run, 41 of 128 groups per update had a reward std under 0.05 and 31 of
        # those were pre-grasped ones, which are near-identical by construction
        # whenever none of the eight lifts. About a third of every update was
        # rollout noise amplified to full scale.
        #
        # This is DAPO's dynamic sampling, for a dense reward: DAPO drops groups
        # whose samples are all-correct or all-wrong because their advantage is
        # exactly zero; the dense analogue is a group whose spread is below the
        # noise floor. The existing `reward_span > 1e-6` test is the literal
        # translation and never fires -- informative_groups has equalled
        # groups_collected on every update of every run.
        #
        # 0.0 keeps every group, which is the behaviour before this existed.
        self.min_group_reward_std = max(0.0, float(min_group_reward_std))
        # >0 appends a frozen fixed-projection SmolVLA vision feature of this
        # width to the residual state so the residual can localize the target.
        self.vision_feature_dim = max(0, int(vision_feature_dim))
        # Reset-on-drift is configured on the resetter (which parses task
        # metadata); the rollout loop lives here on the collector, so mirror the
        # settings across. getattr defaults keep it inert if the resetter type
        # does not define them.
        self.reset_on_drift = bool(getattr(resetter, "reset_on_drift", False))
        self.reset_on_drift_patience = max(
            1, int(getattr(resetter, "reset_on_drift_patience", 4))
        )
        self.reset_on_drift_penalty = float(
            getattr(resetter, "reset_on_drift_penalty", 0.0)
        )
        self.reset_on_drift_min_increase = max(
            0.0, float(getattr(resetter, "reset_on_drift_min_increase", 0.001))
        )
        self.store_vla_records = bool(store_vla_records)
        self.vla_update_max_records = max(0, int(vla_update_max_records))
        self.actions_per_policy_decision = max(
            1,
            min(
                int(actions_per_policy_decision),
                int(trainer.chunk_size),
            ),
        )
        self.smolvla_microbatch_size = max(0, int(smolvla_microbatch_size))
        self.normalize_advantage = bool(normalize_advantage)
        self.advantage_clip_abs = float(advantage_clip_abs)
        self.dynamic_min_pass_rate = float(dynamic_min_pass_rate)
        self.dynamic_max_pass_rate = float(dynamic_max_pass_rate)
        self.dynamic_sampling = bool(dynamic_sampling)
        self.move_to_distance_reward = move_to_distance_reward
        self.catch_release_dense_reward = catch_release_dense_reward
        self.group_selection = str(group_selection).lower()
        if self.group_selection not in {"uniform", "best", "softmax"}:
            raise ValueError(
                f"Unsupported rank-local GRPO selection: {group_selection!r}."
            )
        self.profile = bool(profile)
        self.torch = backend.torch
        self.device = backend.device
        self._sample_generator = self.torch.Generator(device=self.device)
        self._world_rows = self.torch.arange(
            self.layout.worlds_per_rank,
            dtype=self.torch.int64,
            device=self.device,
        )

    def _task_thresholds(self) -> BatchedTaskThresholds:
        move_to = self.move_to_distance_reward
        catch_release = self.catch_release_dense_reward
        return BatchedTaskThresholds(
            move_to_xy_low=(
                0.0 if move_to is None else float(move_to.xy_window_low)
            ),
            move_to_xy=(
                0.02 if move_to is None else float(move_to.xy_window_high)
            ),
            container_xy=(
                0.03
                if catch_release is None
                else max(
                    float(catch_release.plate_radius),
                    float(catch_release.bowl_radius),
                )
            ),
            container_z=(
                0.12
                if catch_release is None
                else float(catch_release.container_z_tolerance)
            ),
            minimum_target_motion=(
                0.04 if catch_release is None else 0.0
            ),
        )

    def _sync_for_profile(self) -> None:
        if self.profile:
            self.torch.cuda.synchronize(self.device)

    def _goal_slots(self, reset: BatchedReset) -> Any:
        """Slot the reward shapes toward, per world."""

        return goal_slots_for_reset(self.torch, reset)

    def _update_physical_grasp(
        self,
        reset: BatchedReset,
        low_dim: Any,
        active_mask: Any,
    ) -> tuple[Any, Any, dict[str, Any]]:
        """Evaluate a free-body grasp from persistent bilateral contact physics."""

        rows = self._world_rows
        target_slots = reset.task_state.target_slots
        target_position = low_dim.object_positions[rows, target_slots]
        target_quaternion = low_dim.object_quaternions[rows, target_slots]
        relative_position = target_position - low_dim.ee_position
        relative_quaternion = _relative_quaternion(
            low_dim.ee_quaternion, target_quaternion
        )
        relative_position_slip = self.torch.linalg.vector_norm(
            relative_position - reset.previous_relative_position, dim=-1
        )
        quaternion_dot = (
            relative_quaternion * reset.previous_relative_quaternion
        ).sum(dim=-1).abs().clamp(max=1.0)
        relative_orientation_slip = 2.0 * self.torch.acos(quaternion_dot)
        stable_relative_pose = (
            relative_position_slip
            <= float(_GRASP_MAX_RELATIVE_POSITION_SLIP_M)
        ) & (
            relative_orientation_slip
            <= float(_GRASP_MAX_RELATIVE_ORIENTATION_SLIP_RAD)
        )
        contacts = self.backend.finger_object_contact_metrics(target_slots)
        left_loaded = contacts.left_normal_force >= float(_GRASP_MIN_PAD_FORCE_N)
        right_loaded = contacts.right_normal_force >= float(_GRASP_MIN_PAD_FORCE_N)
        force_ok = left_loaded & right_loaded
        loaded_finger_contact = (left_loaded | right_loaded) & active_mask
        persistent_candidate = (
            reset.grasp_eligible
            & active_mask
            & contacts.bilateral_contact
            & force_ok
            & stable_relative_pose
        )
        reset.bilateral_contact_steps.copy_(
            self.torch.where(
                persistent_candidate,
                reset.bilateral_contact_steps + 1,
                self.torch.zeros_like(reset.bilateral_contact_steps),
            )
        )
        lifted = target_position[:, 2] >= (
            reset.task_state.support_surface_z
            + reset.target_rest_height
            + float(_GRASP_MIN_LIFT_M)
        )
        release_open = (
            low_dim.gripper_opening >= reset.task_state.release_threshold
        )
        physical_grasp = (
            persistent_candidate
            & (
                reset.bilateral_contact_steps
                >= int(_GRASP_PERSISTENCE_STEPS)
            )
        )
        if not getattr(reset.task_state, "contact_based_grasp", False):
            physical_grasp &= ~release_open
        reset.physical_grasp.copy_(physical_grasp)
        reset.previous_relative_position.copy_(relative_position)
        reset.previous_relative_quaternion.copy_(relative_quaternion)
        # Contact-CONDITIONED versions of the pose test. The plain
        # relative_position_slip_m mean below is taken over every active
        # grasp-eligible step, most of which are free-space approach steps where
        # the "slip" is just how fast the gripper is closing on the object -- so
        # it falls whenever the policy moves less, which is the behaviour under
        # investigation rather than evidence about it. These three are gated on
        # the pads actually being loaded, so they say whether the 8 mm stability
        # test ever rejects a real grasp. Measured on the CPU reference engine,
        # slip while held peaks at 0.46-3.52 mm across a scripted lift and a
        # full-sigma Gaussian one, and is LOWEST during the fastest lift, so the
        # expected reading is a reject rate at or near zero.
        contact_loaded = contacts.bilateral_contact & force_ok
        physical_release = reset.task_state.ever_grasped & ~physical_grasp & release_open
        if getattr(reset.task_state, "contact_based_grasp", False):
            physical_release &= ~loaded_finger_contact
        diagnostics = {
            "bilateral_contact": contacts.bilateral_contact,
            "left_pad_force_n": contacts.left_normal_force,
            "right_pad_force_n": contacts.right_normal_force,
            "relative_position_slip_m": relative_position_slip,
            "relative_orientation_slip_rad": relative_orientation_slip,
            "stable_relative_pose": stable_relative_pose,
            "contact_loaded": contact_loaded,
            "loaded_finger_contact": loaded_finger_contact,
            "contact_loaded_pose_rejected": contact_loaded & ~stable_relative_pose,
            "slip_while_loaded_m": self.torch.where(
                contact_loaded,
                relative_position_slip,
                self.torch.zeros_like(relative_position_slip),
            ),
            "physically_lifted": lifted,
            "physical_grasp": physical_grasp,
            "physical_release": physical_release,
        }
        return low_dim, physical_grasp, diagnostics

    def collect_round(
        self,
        *,
        update_index: int,
        round_index: int,
    ) -> CollectorRound:
        torch = self.torch
        reset_start = time.perf_counter()
        reset = self.resetter.reset(
            update_index=update_index, round_index=round_index
        )
        # SNAPSHOT NOW. `reset.physical_grasp` is LIVE state, not a record of
        # the start: `_update_physical_grasp` calls `.copy_()` into it on every
        # env step, and it additionally requires `active_mask`, so after the
        # rollout it reads "was still running and still holding at the final
        # step" -- False for every terminated episode. Read after the loop it
        # said almost nothing was a caught start, which silently made the
        # uncaught-only approach gate a no-op and made the composed-fraction
        # quota classify nearly the whole bank as composed.
        caught_at_reset = reset.physical_grasp.detach().clone()
        round_seed = (
            self.resetter.base_seed
            + self.resetter.rank * 1_000_003
            + int(update_index) * 10_000_019
            + int(round_index) * 100_003
            + 71
        )
        self._sample_generator.manual_seed(round_seed)
        self._sync_for_profile()
        reset_time = time.perf_counter() - reset_start

        worlds = int(self.layout.worlds_per_rank)
        group_size = int(self.layout.group_size)
        world_camera_views = None
        camera_metrics = {}
        if self.camera_dropout_per_view:
            group_camera_views = sample_group_camera_views(
                torch, groups=self.layout.groups_per_rank,
                probability=self.camera_dropout_per_view, seed=round_seed + 911,
            )
            camera_metrics = {
                f"camera_groups/{name}_count": float((group_camera_views == view_id).sum())
                for view_id, name in enumerate(CAMERA_VIEWS)
            }
            world_camera_views = group_camera_views.to(self.device).repeat_interleave(group_size)
        active = torch.ones(
            (worlds,), dtype=torch.bool, device=self.device
        )
        nonfinite = NonFiniteEpisodeGuard(self.backend, torch, worlds, self.device)
        candidate_success = torch.zeros_like(active)
        candidate_rewards = torch.zeros(
            (worlds,), dtype=torch.float32, device=self.device
        )
        three_stage = ThreeStageMilestones.zeros(torch, worlds, self.device)
        if self.three_stage_lift_hold_steps > 1:
            three_stage.approached.fill_(True)
        previous_opening = (
            self.backend.low_dim_observations().gripper_opening.clone()
        )
        sampled_actions = torch.zeros((), dtype=torch.int64, device=self.device)
        actions_per_world = torch.zeros(
            (worlds,), dtype=torch.int64, device=self.device
        )
        latent = bool(getattr(self.trainer, "latent_likelihood", False))
        if latent and self.store_vla_records:
            raise RuntimeError(
                "The latent likelihood has no LoRA update path; VLA capture must be off."
            )
        record_lists: dict[str, list[Any]] = {
            "state": [],
            "prior": [],
            "action": [],
            "action_index": [],
            "old_log_prob": [],
            "world_index": [],
        }
        latent_telemetry = None
        likelihood_code = 0
        if latent:
            from rl_vla_bootstrapping.policy.latent_correction_policy import (
                ACTION_LIKELIHOOD_CODES,
                ACTION_LIKELIHOOD_LATENT,
            )

            likelihood_code = int(ACTION_LIKELIHOOD_CODES[ACTION_LIKELIHOOD_LATENT])
            # The controller command and the scored latent sample are stored
            # separately; there is no "action" column a Gaussian could score.
            del record_lists["action"]
            for key in ("executed_action", "policy_sample", "behavior_mean_offset", "likelihood_version"):
                record_lists[key] = []
            latent_telemetry = LatentRolloutTelemetry(torch, int(self.trainer.action_dim))
        if self.split_credit_at_grasp:
            # Which phase each record belongs to. Appended BEFORE the physics
            # step, so it reads "was this action taken while already holding?"
            record_lists["post_grasp_record"] = []
        if self.three_stage_sparse_credit:
            # Stage pursued by the action about to be taken: 0 approach,
            # 1 pickup, 2 placement. Appended before physics, like the legacy
            # grasp split, so the action that earns a milestone belongs to the
            # milestone it was trying to earn.
            record_lists["credit_stage"] = []
        # Per-episode exploration offset: one draw per world, drawn HERE (after
        # the reset, before the first decision) and held for the whole episode.
        # The eight candidates of a GRPO group share a start and get eight
        # different offsets, which is what makes the group a finite-difference
        # probe along sustained-bias directions instead of eight draws from the
        # same driftless per-step noise. None when the feature is off, and then
        # nothing below this line changes behaviour.
        episode_offsets = self.trainer.sample_episode_offsets(
            worlds, generator=self._sample_generator
        )
        offset_std_row = (
            None
            if episode_offsets is None
            else self.trainer.episode_offset_std.unsqueeze(0).expand(
                worlds, -1
            ).contiguous()
        )
        if episode_offsets is not None and not latent:
            # The offset STD in effect per record, not the realised offset.
            # Scoring against the marginal N(mu, sigma^2 + s^2) needs only the
            # width; the draw itself never has to be replayed. (The latent
            # likelihood records the realized effective offset instead.)
            record_lists["offset_std"] = []
        valid_masks: list[Any] = []
        timings = {
            "render_time_s": 0.0,
            "smolvla_time_s": 0.0,
            "policy_time_s": 0.0,
            "physics_time_s": 0.0,
            "reward_time_s": 0.0,
        }
        grasp_diagnostic_totals = {
            name: torch.zeros(
                (), dtype=torch.float32, device=self.device
            )
            for name in (
                "observations",
                "bilateral_contact",
                "left_pad_force_n",
                "right_pad_force_n",
                "relative_position_slip_m",
                "relative_orientation_slip_rad",
                "stable_relative_pose",
                "physically_lifted",
                "physical_grasp",
                "physical_release",
                "contact_loaded",
                "loaded_finger_contact",
                "contact_loaded_pose_rejected",
                "slip_while_loaded_m",
            )
        }
        # Sustained post-grasp z command, per world. The lift needs the MEAN
        # a_z held above the loaded plant's dead zone for ~13 consecutive env
        # steps; i.i.d. per-step noise explores that sustained bias with std
        # sigma/sqrt(N), so these two numbers say directly whether the policy is
        # commanding a lift or whether the occasional lift is a noise excursion.
        # The episode std is the width of the exploration distribution over
        # sustained bias -- the quantity --episode-offset-std widens.
        post_grasp_action_z_sum = torch.zeros(
            (worlds,), dtype=torch.float32, device=self.device
        )
        post_grasp_action_steps = torch.zeros_like(post_grasp_action_z_sum)
        # Post-grasp diagnostics. physical_grasp_rate and physical_lift_rate say
        # THAT two thirds of grasps never become lifts, not why. These separate
        # the three candidate explanations: a late first_grasp_step means the
        # episode runs out before a lift is possible, a post_grasp_rise near zero
        # means the policy never commands up, and a healthy rise with a low lift
        # rate means it lifts and then settles before the terminal step (the GRPO
        # return is the last active step's reward, so a transient lift scores as
        # no lift).
        first_grasp_step = torch.full(
            (worlds,), -1, dtype=torch.int64, device=self.device
        )
        ee_z_at_first_grasp = torch.zeros(
            (worlds,), dtype=torch.float32, device=self.device
        )
        # Return for the PRE-grasp segment: the dense reward at the moment the
        # grasp latches. It answers "did this approach reach a good grasp?" and
        # is deliberately blind to whether the lift then worked, which is the
        # whole point of splitting the credit.
        reward_at_first_grasp = torch.zeros(
            (worlds,), dtype=torch.float32, device=self.device
        )
        peak_ee_z_after_grasp = torch.zeros(
            (worlds,), dtype=torch.float32, device=self.device
        )
        max_decisions = int(reset.horizons.max().detach().cpu().item())
        goal_slots = self._goal_slots(reset)
        drift_counter = torch.zeros(
            (worlds,), dtype=torch.int64, device=self.device
        )
        prev_goal_distance = torch.full(
            (worlds,), float("inf"), dtype=torch.float32, device=self.device
        )
        drift_terminated_total = torch.zeros(
            (), dtype=torch.float32, device=self.device
        )
        prior_target_cosine_first = torch.zeros(
            (worlds,), dtype=torch.float32, device=self.device
        )
        policy_target_cosine_first = torch.zeros_like(
            prior_target_cosine_first
        )
        target_y_start = torch.zeros(
            (worlds,), dtype=torch.float32, device=self.device
        )
        residual_target_cosine_first = torch.zeros_like(
            prior_target_cosine_first
        )
        # How much the trainable path actually moves the action, and where it
        # points. policy_target_cosine minus prior_target_cosine has been
        # NEGATIVE in every run measured (-0.005, -0.005, -0.022): the composed
        # policy is aligned no better than the frozen prior it sits on. Two very
        # different causes produce that -- a residual near zero (the head is not
        # learning) or a large residual pointed the wrong way (it is learning
        # something orthogonal to the task) -- and they need opposite fixes.
        # These separate them. Measured on the deterministic mean action, not
        # the sampled one, so exploration noise (sigma ~ 0.25) does not swamp it.
        residual_norm_sum = torch.zeros(
            (), dtype=torch.float32, device=self.device
        )
        prior_norm_sum = torch.zeros_like(residual_norm_sum)
        action_norm_observations = torch.zeros_like(residual_norm_sum)
        # Deepest the object was pushed BELOW its rest height at any point in
        # the episode. Tests the pressing hypothesis directly: grasp quality and
        # lift are anti-correlated (corr -0.786 over 451 updates), and the
        # mechanism that would explain it is the gripper pinning the object
        # against the desk to maximize pad force, bilateral contact and pose
        # stability. If that is what is happening this climbs as the run
        # proceeds; if it stays near zero the correlation is something else and
        # the grasp-bonus gate is treating the wrong cause.
        peak_press_depth = torch.zeros(
            (worlds,), dtype=torch.float32, device=self.device
        )
        vla_capture: dict[str, Any] | None = None

        for decision in range(max_decisions):
            live_indices = None
            if self.active_only_inference:
                live_indices = torch.nonzero(active & (decision < reset.horizons), as_tuple=False).flatten()
                if live_indices.numel() == 0:
                    break
            self._sync_for_profile()
            started = time.perf_counter()
            cameras = self.backend.render_policy_cameras()
            if world_camera_views is not None:
                cameras = mask_policy_cameras(cameras, world_camera_views)
            self._sync_for_profile()
            timings["render_time_s"] += time.perf_counter() - started

            low_dim = self.backend.low_dim_observations()
            # Proprioception-only width (the vision feature is appended after the
            # SmolVLA forward, since it comes FROM that forward). SmolVLA sees the
            # narrow state; the residual sees narrow + vision.
            proprio_state_dim = int(self.trainer.state_dim) - self.vision_feature_dim
            state_tensor = build_smolvla_state_tensor(
                ee_position=low_dim.ee_position,
                ee_yaw=low_dim.ee_yaw,
                gripper_opening=low_dim.gripper_opening,
                object_positions=low_dim.object_positions,
                target_slots=reset.task_state.target_slots,
                state_dim=proprio_state_dim,
                include_relative_target=self.include_relative_target,
                goal_slots=goal_slots,
            )
            self._sync_for_profile()
            started = time.perf_counter()
            if live_indices is not None:
                prior, vision_feature = sample_active_priors(
                    self.runtime, cameras, state_tensor, reset.instructions,
                    live_indices, self.vision_feature_dim, self.smolvla_microbatch_size,
                )
                if self.vision_feature_dim > 0:
                    state_tensor = torch.cat([state_tensor, vision_feature.to(state_tensor.dtype)], dim=-1)
            elif self.vision_feature_dim > 0:
                prior, vision_feature = (
                    self.runtime.sample_cdpr_chunks_and_vision_from_tensors(
                        primary_images=cameras.overview,
                        wrist_images=cameras.wrist,
                        states=state_tensor,
                        instructions=reset.instructions,
                        vision_dim=self.vision_feature_dim,
                        microbatch_size=self.smolvla_microbatch_size,
                    )
                )
                state_tensor = torch.cat(
                    [state_tensor, vision_feature.to(dtype=state_tensor.dtype)],
                    dim=-1,
                )
            else:
                prior = self.runtime.sample_cdpr_chunks_from_tensors(
                    primary_images=cameras.overview,
                    wrist_images=cameras.wrist,
                    states=state_tensor,
                    instructions=reset.instructions,
                    microbatch_size=self.smolvla_microbatch_size,
                )
            self._sync_for_profile()
            timings["smolvla_time_s"] += time.perf_counter() - started

            started = time.perf_counter()
            # Gate the offset on already holding the object, when asked, so it
            # perturbs only the phase where +z earns reward. This is also the
            # form the plant probe measured: there the oracle drove the approach
            # and the offset began at the latch.
            #
            # It is NOT why the first two runs failed. An ungated run and a
            # gated one collapsed indistinguishably, because the estimator made
            # the offset invisible to the gradient either way -- see
            # _marginal_log_std. The gate is worth keeping on its own terms; it
            # was never the fix. (That "invisible" diagnosis is superseded: see
            # _marginal_log_std. The latent likelihood conditions on the
            # realized gated offset recorded below.)
            step_offsets = episode_offsets
            step_offset_std = offset_std_row
            if episode_offsets is not None and (
                self.episode_offset_after_grasp
                or self.three_stage_sparse_credit
            ):
                # Exact-task mode waits for the 5 cm held-lift milestone. A
                # gripper offset immediately after contact can open the hand
                # before pickup is earned; after M2 it explores the sustained
                # opening that placement needs without perturbing M1/M2.
                holding = (
                    three_stage.picked_up
                    if self.three_stage_sparse_credit
                    else first_grasp_step >= 0
                )
                if (
                    reset.prelifted is not None
                    and not self.three_stage_sparse_credit
                ):
                    # Pre-grasped worlds start holding, but first_grasp_step is
                    # only set once an env step has run. Without this they would
                    # miss the offset on decision 0 -- and they are exactly the
                    # regime the plant probe measured.
                    holding = holding | reset.prelifted.to(dtype=torch.bool)
                step_offsets = gate_episode_offsets(episode_offsets, holding)
                step_offset_std = gate_episode_offsets(offset_std_row, holding)
            latent_sample = None
            if latent:
                # Same generator draw as the legacy sampler; the realized gated
                # offset of THIS decision is stored with every slot it produces.
                latent_sample = self.trainer.sample_latent_action_chunks_tensor(
                    states=state_tensor,
                    priors=prior,
                    action_count=self.actions_per_policy_decision,
                    generator=self._sample_generator,
                    mean_offset=step_offsets,
                    with_components=True,
                )
                actions = latent_sample["executed_action"]
                log_probs = latent_sample["old_log_prob"]
                action_means = latent_sample["mean"]
                latent_telemetry.record_decision(
                    latent_sample["components"], active & (decision < reset.horizons)
                )
            else:
                actions, log_probs, action_means = (
                    self.trainer.sample_action_chunks_tensor(
                        states=state_tensor,
                        priors=prior,
                        action_count=self.actions_per_policy_decision,
                        generator=self._sample_generator,
                        mean_offset=step_offsets,
                        offset_std=step_offset_std,
                    )
                )

            # Residual magnitude over the whole rollout, on the mean action.
            taken = int(action_means.shape[1])
            residual_chunk = action_means - prior[:, :taken]
            residual_norm_sum += torch.linalg.vector_norm(
                residual_chunk, dim=-1
            ).sum()
            prior_norm_sum += torch.linalg.vector_norm(
                prior[:, :taken], dim=-1
            ).sum()
            action_norm_observations += float(
                residual_chunk.shape[0] * residual_chunk.shape[1]
            )

            if decision == 0:
                # Real-scene goal-direction probe: does the first-step XY action
                # point toward the true target? cosine ~ +1 goal-directed,
                # ~0 task-blind, <0 anti-directed. Measured for the frozen VLA
                # prior and for the composed prior+residual policy so we can see
                # whether the residual is learning direction the prior lacks.
                target0 = gather_world_slots(
                    low_dim.object_positions, reset.task_state.target_slots
                )
                target_y_start = target0[:, 1].detach().clone()
                rel_xy0 = (target0 - low_dim.ee_position)[:, :2]
                prior_target_cosine_first = _cosine_2d(
                    prior[:, 0, :2], rel_xy0
                )
                policy_target_cosine_first = _cosine_2d(
                    actions[:, 0, :2], rel_xy0
                )
                # The residual's OWN direction, independent of the prior it is
                # added to. Near +1 means it is pushing toward the object and
                # the prior is what drags the sum down; near 0 means it is
                # adding motion unrelated to the task.
                residual_target_cosine_first = _cosine_2d(
                    (action_means[:, 0, :2] - prior[:, 0, :2]), rel_xy0
                )
                if self.store_vla_records and self.vla_update_max_records > 0:
                    # Capped subsample of whole groups for the LoRA update:
                    # store the SmolVLA inputs + taken first action + behaviour
                    # log-prob + detached prior (KL reference). Images as fp16
                    # to bound memory; advantages are filled in after the round.
                    idx = vla_capture_world_indices(
                        reset.horizons, group_size, self.vla_update_max_records
                    )
                    cap = int(idx.numel())
                    vla_capture = {
                        "world_index": idx,
                        "overview": cameras.overview[idx].to(torch.float16),
                        "wrist": cameras.wrist[idx].to(torch.float16),
                        "state": state_tensor[idx].detach(),
                        "instruction": [
                            reset.instructions[int(i)] for i in idx.tolist()
                        ],
                        "action": actions[idx, 0].detach(),
                        "action_index": torch.zeros(
                            (cap,), dtype=torch.int64, device=self.device
                        ),
                        "old_log_prob": log_probs[idx, 0].detach(),
                        "prior_ref": prior[idx].detach(),
                    }
                    if step_offset_std is not None:
                        vla_capture["offset_std"] = step_offset_std[idx]
            self._sync_for_profile()
            timings["policy_time_s"] += time.perf_counter() - started

            for action_index in range(self.actions_per_policy_decision):
                step_active = active & (decision < reset.horizons)
                # Phase of the action about to be taken. Read before the step,
                # so a record is "post-grasp" only if the world was ALREADY
                # holding when it chose this action.
                holding_now = first_grasp_step >= 0
                if reset.prelifted is not None:
                    holding_now = holding_now | reset.prelifted.to(
                        dtype=torch.bool
                    )
                record_lists["state"].append(state_tensor.detach())
                record_lists["prior"].append(prior.detach())
                if latent_sample is not None:
                    for key, value in latent_slot_records(
                        torch, latent_sample, action_index, likelihood_code
                    ).items():
                        record_lists[key].append(value)
                    latent_telemetry.record_slot(latent_sample, action_index, step_active)
                else:
                    record_lists["action"].append(actions[:, action_index].detach())
                    record_lists["old_log_prob"].append(
                        log_probs[:, action_index].detach()
                    )
                record_lists["action_index"].append(
                    torch.full(
                        (worlds,),
                        action_index,
                        dtype=torch.int64,
                        device=self.device,
                    )
                )
                record_lists["world_index"].append(
                    torch.arange(
                        worlds, dtype=torch.int64, device=self.device
                    )
                )
                if self.split_credit_at_grasp:
                    record_lists["post_grasp_record"].append(
                        holding_now.clone()
                    )
                if self.three_stage_sparse_credit:
                    credit_stage = torch.where(
                        three_stage.approached,
                        torch.where(
                            three_stage.picked_up,
                            torch.full_like(first_grasp_step, THREE_STAGE_PLACEMENT),
                            torch.full_like(first_grasp_step, THREE_STAGE_PICKUP),
                        ),
                        torch.full_like(first_grasp_step, THREE_STAGE_APPROACH),
                    )
                    record_lists["credit_stage"].append(credit_stage)
                if step_offset_std is not None and not latent:
                    # The width ACTUALLY in effect for this decision, gated or
                    # not. Recording the ungated constant would price a
                    # behaviour distribution the rollout never sampled from.
                    record_lists["offset_std"].append(step_offset_std)
                valid_masks.append(step_active)
                sampled_actions += step_active.sum()
                actions_per_world += step_active.to(dtype=torch.int64)

                self._sync_for_profile()
                started = time.perf_counter()
                low_dim = self.backend.step(
                    actions[:, action_index], step_active
                )
                # A world reset for divergence ends here: this step's
                # observation is already the base state, so it is neither
                # scored nor stepped again. Its records are dropped below.
                step_active = nonfinite.after_step(step_active)
                active.logical_and_(~nonfinite.live)
                low_dim, caught_target, grasp_diagnostics = (
                    self._update_physical_grasp(
                        reset,
                        low_dim,
                        step_active,
                    )
                )
                # Record the first env step at which each world holds a real
                # grasp, and track how high it gets the object afterwards. Only
                # grasp-eligible, still-active worlds count, matching the other
                # grasp diagnostics.
                env_step_index = (
                    decision * self.actions_per_policy_decision + action_index
                )
                newly_grasped = (
                    caught_target
                    & (first_grasp_step < 0)
                    & step_active
                    & reset.grasp_eligible
                )
                first_grasp_step = torch.where(
                    newly_grasped,
                    torch.full_like(first_grasp_step, int(env_step_index)),
                    first_grasp_step,
                )
                ee_z_at_first_grasp = torch.where(
                    newly_grasped, low_dim.ee_position[:, 2], ee_z_at_first_grasp
                )
                peak_ee_z_after_grasp = torch.where(
                    newly_grasped,
                    low_dim.ee_position[:, 2],
                    torch.where(
                        (first_grasp_step >= 0) & step_active,
                        torch.maximum(
                            peak_ee_z_after_grasp, low_dim.ee_position[:, 2]
                        ),
                        peak_ee_z_after_grasp,
                    ),
                )

                # Deepest push below rest height so far. Ratcheted like the
                # peak rise above it, and only over active steps so a finished
                # episode's frozen pose cannot keep contributing.
                target_now = gather_world_slots(
                    low_dim.object_positions, reset.task_state.target_slots
                )
                press_depth = (
                    reset.task_state.support_surface_z
                    + reset.target_rest_height
                    - target_now[:, 2]
                ).clamp_min(0.0)
                peak_press_depth = torch.where(
                    step_active,
                    torch.maximum(peak_press_depth, press_depth),
                    peak_press_depth,
                )

                post_grasp_now = (
                    step_active & reset.grasp_eligible & (first_grasp_step >= 0)
                ).to(dtype=torch.float32)
                post_grasp_action_z_sum += (
                    actions[:, action_index, 2].to(dtype=torch.float32)
                    * post_grasp_now
                )
                post_grasp_action_steps += post_grasp_now

                diagnostic_bool = step_active & reset.grasp_eligible
                diagnostic_mask = diagnostic_bool.to(dtype=torch.float32)
                grasp_diagnostic_totals["observations"] += (
                    diagnostic_mask.sum()
                )
                for name, values in grasp_diagnostics.items():
                    # torch.where, not `values * mask`: a spurious inf contact
                    # force in a masked-out world would otherwise give inf*0=NaN
                    # and poison an observational mean (harmless in move-to, but
                    # it corrupts the real grasp diagnostics in stage 2). Zero
                    # the excluded worlds before they can contribute.
                    grasp_diagnostic_totals[name] += torch.where(
                        diagnostic_bool,
                        values.to(dtype=torch.float32),
                        torch.zeros_like(diagnostic_mask),
                    ).sum()
                self._sync_for_profile()
                timings["physics_time_s"] += time.perf_counter() - started

                started = time.perf_counter()
                result = evaluate_active_sparse_tasks(
                    state=reset.task_state,
                    ee_position=low_dim.ee_position,
                    object_positions=low_dim.object_positions,
                    gripper_opening=low_dim.gripper_opening,
                    caught_target=caught_target,
                    active_mask=step_active,
                    max_steps=10_000,
                    thresholds=self._task_thresholds(),
                    move_to_distance_reward=self.move_to_distance_reward,
                    catch_release_dense_reward=(
                        self.catch_release_dense_reward
                    ),
                    bilateral_contact=grasp_diagnostics["bilateral_contact"],
                    loaded_finger_contact=grasp_diagnostics["loaded_finger_contact"],
                )
                if self.three_stage_sparse_credit:
                    three_stage = advance_three_stage_milestones(
                        three_stage,
                        reset=reset,
                        low_dim=low_dim,
                        result=result,
                        physical_grasp=caught_target,
                        gripper_command=actions[:, action_index, 4],
                        previous_opening=previous_opening,
                        active_mask=step_active,
                        approach_distance_m=self.three_stage_approach_distance_m,
                        approach_min_opening=self.three_stage_approach_min_opening,
                        approach_max_object_displacement_m=(
                            self.three_stage_approach_max_object_displacement_m
                        ),
                        lift_height_m=self.three_stage_lift_height_m,
                        lift_hold_steps=self.three_stage_lift_hold_steps,
                    )
                    candidate_rewards.copy_(
                        three_stage.approached.to(dtype=torch.float32)
                        + three_stage.picked_up.to(dtype=torch.float32)
                        + three_stage.placed.to(dtype=torch.float32)
                    )
                    candidate_success.copy_(three_stage.placed)
                else:
                    candidate_rewards.copy_(
                        torch.where(
                            step_active,
                            result.rewards.to(dtype=torch.float32),
                            candidate_rewards,
                        )
                    )
                if self.split_credit_at_grasp:
                    reward_at_first_grasp = torch.where(
                        newly_grasped,
                        result.rewards.to(dtype=torch.float32),
                        reward_at_first_grasp,
                    )
                if not self.three_stage_sparse_credit:
                    candidate_success.logical_or_(result.success)
                previous_opening = torch.where(
                    step_active, low_dim.gripper_opening, previous_opening
                )
                active.logical_and_(~result.terminated)
                if self.reset_on_drift:
                    goal_pos = low_dim.object_positions[
                        self._world_rows, goal_slots
                    ]
                    goal_distance = torch.linalg.vector_norm(
                        (goal_pos - low_dim.ee_position)[:, :2], dim=-1
                    )
                    drifted = goal_distance > (
                        prev_goal_distance + self.reset_on_drift_min_increase
                    )
                    # Count consecutive drift steps; reset the counter on any
                    # step that made progress. Only stepped worlds update.
                    drift_counter = torch.where(
                        step_active & drifted,
                        drift_counter + 1,
                        torch.where(
                            step_active,
                            torch.zeros_like(drift_counter),
                            drift_counter,
                        ),
                    )
                    prev_goal_distance = torch.where(
                        step_active, goal_distance, prev_goal_distance
                    )
                    drift_terminate = step_active & (
                        drift_counter >= self.reset_on_drift_patience
                    )
                    # Freeze the terminated trajectory's return to the penalty:
                    # the return is the last active step's reward, so without
                    # this a truncation would reward drifting (it stops the world
                    # at its closer pre-drift point).
                    candidate_rewards.copy_(
                        torch.where(
                            drift_terminate,
                            torch.full_like(
                                candidate_rewards,
                                float(self.reset_on_drift_penalty),
                            ),
                            candidate_rewards,
                        )
                    )
                    drift_terminated_total += drift_terminate.sum().to(
                        dtype=torch.float32
                    )
                    active.logical_and_(~drift_terminate)
                self._sync_for_profile()
                timings["reward_time_s"] += time.perf_counter() - started
            active.logical_and_((decision + 1) < reset.horizons)

        # Backend divergence EVENTS this round, every world counted, finished or
        # not -- the continuity number. What reaches learning is
        # `nonfinite.live`: episodes that diverged while running, which are
        # excluded from the group statistics and the loss below.
        non_finite_worlds = float(nonfinite.finish())
        candidate_valid = ~nonfinite.live
        valid_by_group = (
            candidate_valid.reshape(self.layout.groups_per_rank, group_size)
            if nonfinite.enabled
            else None
        )

        success_by_group = candidate_success.reshape(
            self.layout.groups_per_rank, group_size
        )
        rewards_by_group = candidate_rewards.reshape(
            self.layout.groups_per_rank, group_size
        )
        action_counts_by_group = actions_per_world.reshape(
            self.layout.groups_per_rank, group_size
        )
        if self.group_selection == "best":
            selected_candidate = rewards_by_group.argmax(dim=1)
        elif self.group_selection == "softmax":
            selected_candidate = torch.multinomial(
                torch.softmax(rewards_by_group, dim=1),
                num_samples=1,
                replacement=True,
                generator=self._sample_generator,
            ).squeeze(1)
        else:
            selected_candidate = torch.randint(
                0,
                group_size,
                (self.layout.groups_per_rank,),
                generator=self._sample_generator,
                device=self.device,
            )
        selected_actions = action_counts_by_group.gather(
            1, selected_candidate[:, None]
        ).sum()
        advantages_by_group = torch_group_advantages(
            rewards_by_group,
            normalize=self.normalize_advantage,
            clip_abs=self.advantage_clip_abs,
            valid=valid_by_group,
        )
        world_advantage = advantages_by_group.reshape(-1)
        pass_rate = success_by_group.to(dtype=torch.float32).mean(dim=1)
        if not self.dynamic_sampling:
            informative_group = torch.ones_like(pass_rate, dtype=torch.bool)
        elif (
            self.move_to_distance_reward is not None
            or self.catch_release_dense_reward is not None
        ):
            reward_span = rewards_by_group.amax(dim=1) - rewards_by_group.amin(
                dim=1
            )
            informative_group = reward_span > 1.0e-6
        else:
            informative_group = (
                (pass_rate > self.dynamic_min_pass_rate)
                & (pass_rate < self.dynamic_max_pass_rate)
            )
        informative_world = informative_group.repeat_interleave(group_size)
        # Degeneracy is per RETURN STREAM, not per group. With
        # split_credit_at_grasp there are two returns per world -- the reward at
        # the latch for the approach, the terminal reward for the lift -- and a
        # group can separate one while separating nothing on the other. Masking
        # both on a single test would throw away usable approach gradient
        # because the lift was uniform, which is the exact pairing pre-grasped
        # groups produce.
        if self.min_group_reward_std > 0.0:
            degenerate_terminal = (
                rewards_by_group.std(dim=1, unbiased=False)
                < self.min_group_reward_std
            )
        else:
            degenerate_terminal = torch.zeros_like(
                informative_group, dtype=torch.bool
            )
        usable_terminal_world = (
            informative_world
            & ~degenerate_terminal.repeat_interleave(group_size)
        )

        records = {
            key: torch.cat(values, dim=0)
            for key, values in record_lists.items()
        }
        record_valid = torch.cat(valid_masks, dim=0)
        record_world = records.pop("world_index")
        record_post = None
        usable_pre_world = usable_terminal_world
        stage_usable = None
        stage_advantage = None
        if self.three_stage_sparse_credit:
            milestone_returns = torch.stack(
                (
                    three_stage.approached,
                    three_stage.picked_up,
                    three_stage.placed,
                ),
                dim=0,
            ).to(dtype=torch.float32).reshape(
                THREE_STAGE_COUNT,
                self.layout.groups_per_rank,
                group_size,
            )
            stage_advantage, stage_usable = three_stage_group_credit(
                milestone_returns,
                normalize=self.normalize_advantage,
                clip_abs=self.advantage_clip_abs,
                dynamic_sampling=self.dynamic_sampling,
                dynamic_min_pass_rate=self.dynamic_min_pass_rate,
                dynamic_max_pass_rate=self.dynamic_max_pass_rate,
                min_group_reward_std=self.min_group_reward_std,
                valid=valid_by_group,
            )
            record_stage = records["credit_stage"].to(dtype=torch.int64)
            stage_advantage_world = stage_advantage.reshape(
                THREE_STAGE_COUNT, worlds
            )
            stage_usable_world = stage_usable.repeat_interleave(
                group_size, dim=1
            )
            records["advantage"] = stage_advantage_world[
                record_stage, record_world
            ]
            record_usable = stage_usable_world[
                record_stage, record_world
            ]
            full_task_bonus_rows = None
            record_achieved = (
                milestone_returns.reshape(THREE_STAGE_COUNT, worlds) > 0.5
            )[record_stage, record_world]
            if self.three_stage_full_task_bonus > 0.0:
                records["advantage"], record_usable, full_task_bonus_rows = (
                    add_full_task_bonus(
                        advantage=records["advantage"],
                        usable=record_usable,
                        record_stage=record_stage,
                        record_world=record_world,
                        full_task_advantage=stage_advantage_world[THREE_STAGE_PLACEMENT],
                        full_task_usable=stage_usable_world[THREE_STAGE_PLACEMENT],
                        bonus=self.three_stage_full_task_bonus,
                        achieved=record_achieved,
                        achieved_negative_scale=(
                            self.three_stage_full_task_bonus_achieved_negative_scale
                        ),
                    )
                )
            # Candidate identity for per-candidate stage means. Offset per
            # refill round by concatenate_collector_rounds.
            records["candidate_id"] = record_world.to(dtype=torch.int64)
        elif self.split_credit_at_grasp:
            # Two returns per world instead of one.
            #
            # The GRPO return is the last active step's reward, and that single
            # scalar is broadcast to every step of the trajectory -- so a
            # descent action and a lift action receive IDENTICAL credit even
            # though the task wants opposite z from them. One residual serves
            # both phases, and the campaign's whole history is that improving
            # one costs the other: eleven runs got better at grasping and worse
            # at lifting, and `offset_marginal` did the reverse, buying
            # +0.24 -> +0.32 of post-grasp z at the price of ~19% of grasps.
            #
            # Splitting at the latch gives the approach a return that answers
            # "did this reach a good grasp?" (the dense reward at the moment it
            # latched) and leaves the lift with the terminal reward. Neither
            # segment's gradient is then contaminated by the other's outcome.
            # Episodes that never grasp keep the terminal reward for both, which
            # is exactly today's behaviour.
            pre_returns = torch.where(
                first_grasp_step >= 0, reward_at_first_grasp, candidate_rewards
            )
            pre_returns_by_group = pre_returns.reshape(
                self.layout.groups_per_rank, group_size
            )
            pre_advantage = torch_group_advantages(
                pre_returns_by_group,
                normalize=self.normalize_advantage,
                clip_abs=self.advantage_clip_abs,
                valid=valid_by_group,
            ).reshape(-1)
            if self.min_group_reward_std > 0.0:
                degenerate_pre = (
                    pre_returns_by_group.std(dim=1, unbiased=False)
                    < self.min_group_reward_std
                )
                usable_pre_world = (
                    informative_world
                    & ~degenerate_pre.repeat_interleave(group_size)
                )
            record_post = records.pop("post_grasp_record").to(dtype=torch.bool)
            records["advantage"] = torch.where(
                record_post,
                world_advantage.index_select(0, record_world),
                pre_advantage.index_select(0, record_world),
            )
        else:
            records["advantage"] = world_advantage.index_select(
                0, record_world
            )
        if self.three_stage_sparse_credit:
            pass
        elif record_post is None:
            record_usable = usable_terminal_world.index_select(0, record_world)
        else:
            record_usable = torch.where(
                record_post,
                usable_terminal_world.index_select(0, record_world),
                usable_pre_world.index_select(0, record_world),
            )
        record_diverged = record_valid & ~candidate_valid.index_select(
            0, record_world
        )
        loss_mask = record_valid & record_usable & ~record_diverged
        if self.three_stage_sparse_credit:
            records["loss_weight"] = stage_balanced_record_weights(
                records["credit_stage"], loss_mask
            )
        # A group counts as usable if EITHER return stream survived the filter.
        # With split_credit_at_grasp the two streams are filtered separately --
        # a group can separate the approach while the lift is uniform -- and a
        # group that contributes approach gradient is not a wasted rollout.
        usable_groups = informative_group & ~degenerate_terminal
        if self.three_stage_sparse_credit:
            usable_groups = stage_usable.any(dim=0)
            informative_group = usable_groups
            degenerate_terminal = ~stage_usable[THREE_STAGE_PLACEMENT]
        elif self.split_credit_at_grasp and self.min_group_reward_std > 0.0:
            usable_groups = usable_groups | (
                informative_group & ~degenerate_pre
            )
        vla_records = None
        if vla_capture is not None:
            world_idx = vla_capture.pop("world_index")
            if self.three_stage_sparse_credit:
                # Capture is decision zero, hence always an approach record.
                vla_capture["advantage"] = stage_advantage.reshape(
                    THREE_STAGE_COUNT, worlds
                )[THREE_STAGE_APPROACH].index_select(0, world_idx)
            else:
                vla_capture["advantage"] = world_advantage.index_select(
                    0, world_idx
                )
            # Rank-local provenance; the optimizer consumes the existing loss
            # fields, while audits can verify capture actually covered live rows.
            vla_capture["world_index"] = world_idx
            keep = candidate_valid.index_select(0, world_idx)
            if not bool(keep.all().item()):
                keep_list = keep.tolist()
                vla_capture = {
                    key: (
                        [row for row, kept in zip(value, keep_list) if kept]
                        if isinstance(value, list)
                        else value[keep]
                    )
                    for key, value in vla_capture.items()
                }
            vla_records = vla_capture
        three_stage_metrics: dict[str, float] = {}
        if self.three_stage_sparse_credit:
            valid_stage = records["credit_stage"][record_valid]
            for stage, name, achieved in (
                (THREE_STAGE_APPROACH, "approach", three_stage.approached),
                (THREE_STAGE_PICKUP, "pickup", three_stage.picked_up),
                (THREE_STAGE_PLACEMENT, "placement", three_stage.placed),
            ):
                three_stage_metrics[f"three_stage/{name}_successes"] = float(
                    achieved.sum().item()
                )
                three_stage_metrics[f"three_stage/{name}_success_rate"] = float(
                    achieved.to(dtype=torch.float32).mean().item()
                )
                three_stage_metrics[f"three_stage/{name}_usable_groups"] = float(
                    stage_usable[stage].sum().item()
                )
                three_stage_metrics[f"three_stage/{name}_records"] = float(
                    (valid_stage == stage).sum().item()
                )
                for destination, instruction_name in (
                    ("plate", "put_into_plate"),
                    ("bowl", "put_into_bowl"),
                ):
                    world_destination = (
                        reset.task_state.instruction_ids
                        == int(INSTRUCTION_TO_ID[instruction_name])
                    )
                    destination_worlds = int(world_destination.sum().item())
                    three_stage_metrics[
                        f"three_stage/{destination}_{name}_success_rate"
                    ] = float(
                        (achieved & world_destination).sum().item()
                        / max(1, destination_worlds)
                    )
                    group_destination = (
                        reset.group_instruction_ids
                        == int(INSTRUCTION_TO_ID[instruction_name])
                    )
                    three_stage_metrics[
                        f"three_stage/{destination}_{name}_usable_groups"
                    ] = float(
                        (stage_usable[stage] & group_destination).sum().item()
                    )
            three_stage_metrics.update(three_stage_count_metrics(three_stage, reset.task_state.instruction_ids))
            add_three_stage_rates(three_stage_metrics)
            if self.three_stage_lift_hold_steps > 1:
                sustained = three_stage.diagnostics["sustained_held_lift"]
                for name, starts in (("contact", ~caught_at_reset), ("held", caught_at_reset)):
                    three_stage_metrics[f"hold_lift/{name}_start_count"] = float(starts.sum().item())
                    three_stage_metrics[f"hold_lift/{name}_sustained_count"] = float((starts & sustained).sum().item())
            three_stage_metrics["three_stage/cumulative_score_mean"] = float(
                candidate_rewards.mean().item()
            )
            three_stage_metrics["three_stage/full_task_bonus"] = float(
                self.three_stage_full_task_bonus
            )
            if full_task_bonus_rows is not None:
                bonus_valid = full_task_bonus_rows & record_valid
                bonus_sign = stage_advantage_world[THREE_STAGE_PLACEMENT].index_select(
                    0, record_world
                )
                for stage, name in (
                    (THREE_STAGE_APPROACH, "approach"),
                    (THREE_STAGE_PICKUP, "pickup"),
                ):
                    selected = bonus_valid & (records["credit_stage"] == stage)
                    three_stage_metrics[f"three_stage/{name}_full_task_bonus_records"] = float(
                        selected.sum().item()
                    )
                    three_stage_metrics[
                        f"three_stage/{name}_full_task_bonus_positive_records"
                    ] = float((selected & (bonus_sign > 0)).sum().item())
                    # Rows whose negative bonus was scaled because their own
                    # milestone was reached; 0 whenever the scale is 1.
                    three_stage_metrics[
                        f"three_stage/{name}_full_task_bonus_protected_records"
                    ] = (
                        float((selected & record_achieved & (bonus_sign < 0)).sum().item())
                        if self.three_stage_full_task_bonus_achieved_negative_scale != 1.0
                        else 0.0
                    )
            three_stage_metrics["three_stage/full_task_bonus_achieved_negative_scale"] = float(
                self.three_stage_full_task_bonus_achieved_negative_scale
            )
            three_stage_metrics["three_stage/carry_slip_rate"] = float(
                three_stage.carry_slip.to(dtype=torch.float32).mean().item()
            )
            three_stage_metrics.update(
                target_y_quartile_metrics(
                    torch,
                    target_y=target_y_start,
                    instruction_ids=reset.task_state.instruction_ids,
                    group_size=group_size,
                    stage_usable=stage_usable,
                    record_world=record_world,
                    record_stage=records["credit_stage"].to(dtype=torch.int64),
                    loss_mask=loss_mask,
                    advantage=records["advantage"],
                    plate_id=int(INSTRUCTION_TO_ID["put_into_plate"]),
                    bowl_id=int(INSTRUCTION_TO_ID["put_into_bowl"]),
                )
            )
            three_stage_metrics["three_stage/wrong_place_rate"] = float(
                three_stage.wrong_place.to(dtype=torch.float32).mean().item()
            )
        self._sync_for_profile()
        total_time = reset_time + sum(timings.values())
        grasp_observations = float(
            grasp_diagnostic_totals["observations"].item()
        )
        grasp_denominator = max(1.0, grasp_observations)
        post_grasp = post_grasp_metrics(
            first_grasp_step,
            ee_z_at_first_grasp,
            peak_ee_z_after_grasp,
            reset.prelifted,
        )
        prelifted_start_rate = (
            0.0
            if reset.prelifted is None
            else float(reset.prelifted.to(dtype=torch.float32).mean().item())
        )
        # Split the OUTCOME by starting stage, not just the diagnostics. Without
        # this, a pre-grasped world that succeeds and a normal one that succeeds
        # are the same number, so "the pre-grasped stage produces successes" and
        # "the policy learned to lift" are indistinguishable -- and they call for
        # opposite decisions. Counts, not rates, so the update-boundary all-reduce
        # sums them and the ratio stays exact across ranks.
        prelifted_world = (
            torch.zeros_like(candidate_success)
            if reset.prelifted is None
            else reset.prelifted.to(dtype=torch.bool)
        )
        successes_prelifted = float(
            (candidate_success & prelifted_world).sum().item()
        )
        successes_normal = float(
            (candidate_success & ~prelifted_world).sum().item()
        )
        worlds_prelifted = float(prelifted_world.sum().item())
        worlds_normal = float((~prelifted_world).sum().item())
        # How much spread each group actually has. The advantage is the centred
        # reward divided by THIS, floored at 1e-6, so a group of eight candidates
        # that all did the same thing contributes gradients of the same magnitude
        # as one that separated a success from a failure. Pre-grasped groups are
        # the ones to watch: every candidate starts already holding the object, so
        # if none of them lifts they are near-identical by construction.
        group_reward_std = rewards_by_group.std(dim=1, unbiased=False)
        degenerate_group = group_reward_std < float(
            _DEGENERATE_GROUP_REWARD_STD
        )
        prelifted_group_mask = prelifted_world.reshape(
            self.layout.groups_per_rank, group_size
        )[:, 0]
        aligned_world = (
            torch.zeros_like(prelifted_world)
            if reset.aligned is None
            else reset.aligned.to(dtype=torch.bool)
        )
        skips_approach_group_mask = (
            (prelifted_world | aligned_world)
            .reshape(self.layout.groups_per_rank, group_size)[:, 0]
        )
        # Per GROUP, like every other stage mask here: the caught branch is
        # drawn per group so all eight candidates share it, and taking column 0
        # is exact rather than a vote.
        caught_start_group_mask = (
            caught_at_reset.to(dtype=torch.bool)
            .reshape(self.layout.groups_per_rank, group_size)[:, 0]
        )

        def group_std_mean(selected: Any) -> float:
            count = int(selected.sum().item())
            if count == 0:
                return 0.0
            return float(group_reward_std[selected].mean().item())
        metrics = {
            **timings,
            **three_stage_metrics,
            **camera_metrics,
            **({} if latent_telemetry is None else latent_telemetry.metrics()),
            "reset_time_s": float(reset_time),
            "rollout_time_s": float(total_time),
            "sampled_environment_actions": float(sampled_actions.item()),
            "selected_environment_actions": float(selected_actions.item()),
            "trajectory_work_amplification": float(
                sampled_actions.item() / max(1, selected_actions.item())
            ),
            "sampled_actions_per_second": float(
                sampled_actions.item() / max(total_time, 1.0e-9)
            ),
            "selected_actions_per_second": float(
                selected_actions.item() / max(total_time, 1.0e-9)
            ),
            "smolvla_batch_size": float(worlds),
            "smolvla_inference_microbatch_size": float(
                worlds
                if self.smolvla_microbatch_size <= 0
                else min(worlds, self.smolvla_microbatch_size)
            ),
            "timers_cuda_synchronized": float(self.profile),
            "complete_groups_per_rank": float(self.layout.groups_per_rank),
            "informative_groups": float(informative_group.sum().item()),
            "group_pass_rate_mean": float(pass_rate.mean().item()),
            "non_finite_ee_worlds": non_finite_worlds,
            # Distinct episodes cut short by a divergence reset and excluded
            # from learning (they still count as failures in every rate), and
            # how far each had got -- a divergence that only hits carries is a
            # different problem from one at the approach.
            "non_finite_live_episodes": float(nonfinite.live.sum().item()),
            "non_finite_live_episode_rate": float(
                nonfinite.live.to(dtype=torch.float32).mean().item()
            ),
            "non_finite_after_approach_episodes": float(
                (nonfinite.live & three_stage.approached).sum().item()
            ),
            "non_finite_after_pickup_episodes": float(
                (nonfinite.live & three_stage.picked_up).sum().item()
            ),
            "non_finite_idle_worlds_count": float(nonfinite.idle.sum().item()),
            "non_finite_excluded_records": float(record_diverged.sum().item()),
            "drift_terminations": float(drift_terminated_total.item()),
            "curriculum/horizon_decisions": float(max_decisions),
            "candidate_reward_mean": float(rewards_by_group.mean().item()),
            "candidate_reward_std": float(
                rewards_by_group.std(unbiased=False).item()
            ),
            # Real-scene goal-direction probe (first decision). cosine ~ +1
            # means the action points at the target, ~0 task-blind, <0 away.
            # prior_* is the frozen VLA; policy_* is prior+residual.
            "prior_target_cosine_mean": float(
                prior_target_cosine_first.mean().item()
            ),
            "prior_target_alignment_rate": float(
                (prior_target_cosine_first > 0.0).float().mean().item()
            ),
            "policy_target_cosine_mean": float(
                policy_target_cosine_first.mean().item()
            ),
            "policy_target_alignment_rate": float(
                (policy_target_cosine_first > 0.0).float().mean().item()
            ),
            # Is the trainable path doing anything, and is it aimed?
            # residual_action_norm_mean near zero  -> the head is not learning
            #   and policy == prior by construction.
            # large norm with residual_target_cosine_mean near zero -> it IS
            #   learning, just nothing about the direction to the object.
            # large norm with a positive cosine -> the residual is aimed and
            #   the frozen prior is what drags the composed action off target.
            "residual_action_norm_mean": float(
                (residual_norm_sum / action_norm_observations.clamp_min(1.0))
                .item()
            ),
            "prior_action_norm_mean": float(
                (prior_norm_sum / action_norm_observations.clamp_min(1.0))
                .item()
            ),
            "residual_target_cosine_mean": float(
                residual_target_cosine_first.mean().item()
            ),
            "residual_target_alignment_rate": float(
                (residual_target_cosine_first > 0.0).float().mean().item()
            ),
            # Peak depth the object was pushed below its rest height. Rising as
            # the grasp rate rises is the pressing pathology; flat near zero
            # means the grasp/lift anti-correlation has another cause.
            "object_press_depth_mean_m": float(
                peak_press_depth.mean().item()
            ),
            "object_press_depth_mean_m_prelifted": float(
                peak_press_depth[prelifted_world].mean().item()
                if bool(prelifted_world.any().item())
                else 0.0
            ),
            "dense_move_to_distance_reward": float(
                self.move_to_distance_reward is not None
            ),
            "dense_catch_release_reward": float(
                self.catch_release_dense_reward is not None
            ),
            "records_total": float(loss_mask.numel()),
            "records_informative": float(loss_mask.sum().item()),
            "grasp_diagnostic_observations": grasp_observations,
            "bilateral_pad_contact_rate": float(
                grasp_diagnostic_totals["bilateral_contact"].item()
                / grasp_denominator
            ),
            "left_pad_normal_force_mean_n": float(
                grasp_diagnostic_totals["left_pad_force_n"].item()
                / grasp_denominator
            ),
            "right_pad_normal_force_mean_n": float(
                grasp_diagnostic_totals["right_pad_force_n"].item()
                / grasp_denominator
            ),
            "relative_position_slip_mean_m": float(
                grasp_diagnostic_totals[
                    "relative_position_slip_m"
                ].item()
                / grasp_denominator
            ),
            "relative_orientation_slip_mean_rad": float(
                grasp_diagnostic_totals[
                    "relative_orientation_slip_rad"
                ].item()
                / grasp_denominator
            ),
            "stable_relative_pose_rate": float(
                grasp_diagnostic_totals["stable_relative_pose"].item()
                / grasp_denominator
            ),
            "physical_lift_rate": float(
                grasp_diagnostic_totals["physically_lifted"].item()
                / grasp_denominator
            ),
            "physical_grasp_rate": float(
                grasp_diagnostic_totals["physical_grasp"].item()
                / grasp_denominator
            ),
            "physical_release_rate": float(
                grasp_diagnostic_totals["physical_release"].item()
                / grasp_denominator
            ),
            "loaded_finger_contact_rate": float(
                grasp_diagnostic_totals["loaded_finger_contact"].item()
                / grasp_denominator
            ),
            "grasp_contract_version": 2.0 if getattr(reset.task_state, "contact_based_grasp", False) else 1.0,
            # Contact-conditioned pose test. relative_position_slip_mean_m above
            # is NOT gated on contact and mostly measures approach speed; these
            # are the ones that say whether the 8 mm stability bound rejects a
            # grasp that is physically loaded.
            "contact_loaded_rate": float(
                grasp_diagnostic_totals["contact_loaded"].item()
                / grasp_denominator
            ),
            "pose_reject_rate_while_loaded": float(
                grasp_diagnostic_totals["contact_loaded_pose_rejected"].item()
                / max(
                    1.0,
                    float(grasp_diagnostic_totals["contact_loaded"].item()),
                )
            ),
            # Object clearance above the receptacle at the step the gripper
            # opened, over the worlds that released. This is the number the
            # put_release_max_height gate is calibrated against: it has to sit
            # above the object's own resting clearance (a threshold below that
            # makes the task impossible) and below what a drop looks like.
            # NaN marks a world that never released, so the mean is over
            # releases and the count says how many there were.
            **_release_clearance_metrics(reset.task_state),
            "slip_mean_while_loaded_m": float(
                grasp_diagnostic_totals["slip_while_loaded_m"].item()
                / max(
                    1.0,
                    float(grasp_diagnostic_totals["contact_loaded"].item()),
                )
            ),
            # Sustained post-grasp z command. The mean says whether the policy
            # commands a lift at all; the episode std is how far the exploration
            # distribution reaches along sustained bias, which is what has to
            # clear the loaded plant's dead zone (a_z ~ 0.15) for a lift to
            # happen and what --episode-offset-std widens.
            **_post_grasp_action_z_metrics(
                post_grasp_action_z_sum, post_grasp_action_steps
            ),
            "episode_offset_std_mean": float(
                self.trainer.episode_offset_std.mean().item()
                if hasattr(self.trainer, "episode_offset_std")
                else 0.0
            ),
            # Post-grasp diagnostics, averaged over the worlds that actually
            # grasped (0 when none did, which the companion count makes visible).
            # Read them together with physical_lift_rate:
            #   first_env_step near the horizon  -> no time left to lift
            #   rise_mean_m near 0               -> never commands up
            #   rise_mean_m healthy, lift low    -> lifts then settles, and the
            #     GRPO return is the last active step's reward, so it scores as
            #     no lift.
            # The two means are per-rank and then rank-averaged by the update
            # collective; the counts are similar enough across ranks (same world
            # count, same policy) for that to be the right average.
            **post_grasp,
            # Realized fraction of worlds reset already holding the object, so
            # the configured group fraction can be checked against what the
            # sampler actually produced.
            "prelifted_start_rate": prelifted_start_rate,
            # Outcome by starting stage. successes_prelifted/worlds_prelifted is
            # the question the pre-grasped stage exists to answer: given the
            # grasp for free, does the policy complete the lift?
            "successes_prelifted": successes_prelifted,
            "worlds_prelifted": worlds_prelifted,
            "successes_normal_start": successes_normal,
            "worlds_normal_start": worlds_normal,
            # Within-group reward spread -- the divisor of the GRPO advantage.
            # A falling group_reward_std_mean with a rising degenerate count
            # means more of each update is amplified rollout noise.
            "group_reward_std_mean": float(group_reward_std.mean().item()),
            "group_reward_std_mean_prelifted": group_std_mean(
                prelifted_group_mask
            ),
            "group_reward_std_mean_normal_start": group_std_mean(
                ~prelifted_group_mask
            ),
            # What the filter actually removed this round. dropped_groups is the
            # terminal stream; dropped_groups_pre is the approach stream, which
            # with split credit is a different set. records_dropped is the
            # gradient that would otherwise have been rollout noise.
            "filtered_groups_terminal": float(
                degenerate_terminal.sum().item()
            ),
            "filtered_records": float(
                (record_valid & ~record_usable).sum().item()
            ),
            "valid_records": float(record_valid.sum().item()),
            "filtered_record_fraction": float(
                (record_valid & ~record_usable).sum().item()
            ) / max(1.0, float(record_valid.sum().item())),
            # What dynamic sampling steers on. `usable_group_fraction` is the
            # informative fraction the DAPO oversample factor is 1/x of: at
            # composed bowl's measured 0.0147 success this reads ~0.11, and a
            # single round then supplies ~7 usable groups out of 64.
            "usable_groups": float(usable_groups.sum().item()),
            "usable_group_fraction": float(
                usable_groups.to(dtype=torch.float32).mean().item()
            ),
            "degenerate_reward_groups": float(degenerate_group.sum().item()),
            "degenerate_reward_groups_prelifted": float(
                (degenerate_group & prelifted_group_mask).sum().item()
            ),
        }
        return CollectorRound(
            records=records,
            loss_mask=loss_mask.to(dtype=torch.float32),
            candidate_rewards=rewards_by_group,
            candidate_success=success_by_group,
            group_instruction_ids=reset.group_instruction_ids,
            group_shell_ids=reset.group_shell_ids,
            metrics=metrics,
            usable_groups=usable_groups,
            vla_records=vla_records,
            group_prelifted=prelifted_group_mask,
            group_skips_approach=skips_approach_group_mask,
            group_caught_start=caught_start_group_mask,
            candidate_ever_grasped=(first_grasp_step >= 0).reshape(
                self.layout.groups_per_rank, group_size
            ),
        )

    def validate_round(
        self,
        *,
        round_index: int,
        force_uncaught_container: bool = False,
        camera_view_id: int = 0,
    ) -> ValidationRound:
        """Run one fixed-seed, inference-only validation batch on this GPU.

        ``force_uncaught_container`` runs the COMPOSED placement task: the
        object starts on the desk and the episode is grasp, carry, release.
        See ``BatchedReverseFrontierResetter.reset`` for why the default
        protocol is not that and why this is reported separately.
        """

        torch = self.torch
        if (
            self.move_to_distance_reward is None
            and self.catch_release_dense_reward is None
        ):
            raise RuntimeError(
                "MJWarp held-out dense validation requires a tensorized reward."
            )

        validation_started = time.perf_counter()
        # Validation always runs the full task: approach, grasp, then lift. The
        # pre-grasped pick_up starts exist to train the lift, and scoring the
        # held-out rate on episodes that began already holding the object would
        # make the metric move with the knob rather than with the policy.
        reset = self.resetter.reset(
            update_index=0,
            round_index=round_index,
            allow_prelifted=False,
            force_uncaught_container=bool(force_uncaught_container),
        )
        if reset.group_target_catalog_ids is None:
            raise RuntimeError("Validation reset did not expose target catalogs.")

        worlds = int(self.layout.worlds_per_rank)
        group_size = int(self.layout.group_size)
        world_camera_views = None
        if camera_view_id:
            world_camera_views = torch.full(
                (worlds,), camera_view_id, dtype=torch.long, device=self.device,
            )
        active = torch.ones(
            (worlds,), dtype=torch.bool, device=self.device
        )
        nonfinite = NonFiniteEpisodeGuard(self.backend, torch, worlds, self.device)
        candidate_success = torch.zeros_like(active)
        candidate_rewards = torch.zeros(
            (worlds,), dtype=torch.float32, device=self.device
        )
        three_stage = ThreeStageMilestones.zeros(torch, worlds, self.device)
        previous_opening = (
            self.backend.low_dim_observations().gripper_opening.clone()
        )
        final_xy_distance = torch.full(
            (worlds,),
            float("nan"),
            dtype=torch.float32,
            device=self.device,
        )
        # Where the deterministic policy actually goes.
        #
        # final_xy_distance is misnamed -- it records dense_target_distance,
        # which for pick_up is the 3-D EE->grasp-point distance -- and it has
        # read 0.39-0.42 m at the end of every validation episode of every run,
        # uniformly across objects. Ceiling-minus-grasp-point is 0.405 m, so
        # that is consistent with the policy parking at the top of the
        # workspace, but the distance alone cannot separate "flew up and stayed"
        # from "descended, missed, then left". These three can:
        #   final  -- where it ends
        #   min    -- the lowest it ever reached, i.e. did it descend at all
        #   pinned -- fraction ending within 2 cm of the controller ceiling
        final_ee_z = torch.full(
            (worlds,), float("nan"), dtype=torch.float32, device=self.device
        )
        min_ee_z = torch.full(
            (worlds,), float("inf"), dtype=torch.float32, device=self.device
        )
        # The controller clamp the policy cannot drive above, read from the
        # backend rather than hard-coded, so the pinned-rate stays honest if the
        # bounds are ever retuned. The CPU reference backend exposes the same
        # config; the fallback keeps a stripped test double from crashing here.
        ceiling_z = float(
            max(
                getattr(
                    getattr(self.backend, "config", None),
                    "workspace_z",
                    (0.25, 0.60),
                )
            )
        )
        sampled_actions = torch.zeros(
            (), dtype=torch.int64, device=self.device
        )
        timings = {
            "validation/render_time_s": 0.0,
            "validation/smolvla_time_s": 0.0,
            "validation/policy_time_s": 0.0,
            "validation/physics_time_s": 0.0,
            "validation/reward_time_s": 0.0,
        }
        max_decisions = int(reset.horizons.max().detach().cpu().item())
        goal_slots = self._goal_slots(reset)

        with torch.inference_mode():
            for decision in range(max_decisions):
                self._sync_for_profile()
                started = time.perf_counter()
                cameras = self.backend.render_policy_cameras()
                if world_camera_views is not None:
                    cameras = mask_policy_cameras(cameras, world_camera_views)
                self._sync_for_profile()
                timings["validation/render_time_s"] += (
                    time.perf_counter() - started
                )

                low_dim = self.backend.low_dim_observations()
                proprio_state_dim = (
                    int(self.trainer.state_dim) - self.vision_feature_dim
                )
                state_tensor = build_smolvla_state_tensor(
                    ee_position=low_dim.ee_position,
                    ee_yaw=low_dim.ee_yaw,
                    gripper_opening=low_dim.gripper_opening,
                    object_positions=low_dim.object_positions,
                    target_slots=reset.task_state.target_slots,
                    state_dim=proprio_state_dim,
                    include_relative_target=self.include_relative_target,
                    goal_slots=goal_slots,
                )
                self._sync_for_profile()
                started = time.perf_counter()
                if self.vision_feature_dim > 0:
                    prior, vision_feature = (
                        self.runtime.sample_cdpr_chunks_and_vision_from_tensors(
                            primary_images=cameras.overview,
                            wrist_images=cameras.wrist,
                            states=state_tensor,
                            instructions=reset.instructions,
                            vision_dim=self.vision_feature_dim,
                            microbatch_size=self.smolvla_microbatch_size,
                        )
                    )
                    state_tensor = torch.cat(
                        [state_tensor, vision_feature.to(dtype=state_tensor.dtype)],
                        dim=-1,
                    )
                else:
                    prior = self.runtime.sample_cdpr_chunks_from_tensors(
                        primary_images=cameras.overview,
                        wrist_images=cameras.wrist,
                        states=state_tensor,
                        instructions=reset.instructions,
                        microbatch_size=self.smolvla_microbatch_size,
                    )
                self._sync_for_profile()
                timings["validation/smolvla_time_s"] += (
                    time.perf_counter() - started
                )

                started = time.perf_counter()
                actions = self.trainer.deterministic_action_chunks_tensor(
                    states=state_tensor,
                    priors=prior,
                    action_count=self.actions_per_policy_decision,
                )
                self._sync_for_profile()
                timings["validation/policy_time_s"] += (
                    time.perf_counter() - started
                )

                for action_index in range(self.actions_per_policy_decision):
                    step_active = active & (decision < reset.horizons)
                    sampled_actions += step_active.sum()

                    self._sync_for_profile()
                    started = time.perf_counter()
                    low_dim = self.backend.step(
                        actions[:, action_index], step_active
                    )
                    # A divergence reset ends the episode as a failure; the
                    # base state it returns is not this scene.
                    step_active = nonfinite.after_step(step_active)
                    active.logical_and_(~nonfinite.live)
                    low_dim, caught_target, grasp_diagnostics = (
                        self._update_physical_grasp(
                            reset,
                            low_dim,
                            step_active,
                        )
                    )
                    self._sync_for_profile()
                    timings["validation/physics_time_s"] += (
                        time.perf_counter() - started
                    )

                    ee_z_now = low_dim.ee_position[:, 2].to(
                        dtype=torch.float32
                    )
                    final_ee_z = torch.where(step_active, ee_z_now, final_ee_z)
                    min_ee_z = torch.where(
                        step_active,
                        torch.minimum(min_ee_z, ee_z_now),
                        min_ee_z,
                    )

                    started = time.perf_counter()
                    result = evaluate_active_sparse_tasks(
                        state=reset.task_state,
                        ee_position=low_dim.ee_position,
                        object_positions=low_dim.object_positions,
                        gripper_opening=low_dim.gripper_opening,
                        caught_target=caught_target,
                        active_mask=step_active,
                        max_steps=10_000,
                        thresholds=self._task_thresholds(),
                        move_to_distance_reward=self.move_to_distance_reward,
                        catch_release_dense_reward=(
                            self.catch_release_dense_reward
                        ),
                        bilateral_contact=grasp_diagnostics[
                            "bilateral_contact"
                        ],
                        loaded_finger_contact=grasp_diagnostics["loaded_finger_contact"],
                    )
                    if self.three_stage_sparse_credit:
                        three_stage = advance_three_stage_milestones(
                            three_stage,
                            reset=reset,
                            low_dim=low_dim,
                            result=result,
                            physical_grasp=caught_target,
                            gripper_command=actions[:, action_index, 4],
                            previous_opening=previous_opening,
                            active_mask=step_active,
                            approach_distance_m=(
                                self.three_stage_approach_distance_m
                            ),
                            approach_min_opening=(
                                self.three_stage_approach_min_opening
                            ),
                            approach_max_object_displacement_m=(
                                self.three_stage_approach_max_object_displacement_m
                            ),
                            lift_height_m=self.three_stage_lift_height_m,
                        )
                        candidate_rewards.copy_(
                            three_stage.approached.to(dtype=torch.float32)
                            + three_stage.picked_up.to(dtype=torch.float32)
                            + three_stage.placed.to(dtype=torch.float32)
                        )
                        candidate_success.copy_(three_stage.placed)
                    else:
                        candidate_rewards.copy_(
                            torch.where(
                                step_active,
                                result.rewards.to(dtype=torch.float32),
                                candidate_rewards,
                            )
                        )
                    final_xy_distance.copy_(
                        torch.where(
                            step_active,
                            result.diagnostics["dense_target_distance"].to(
                                dtype=torch.float32
                            ),
                            final_xy_distance,
                        )
                    )
                    if not self.three_stage_sparse_credit:
                        candidate_success.logical_or_(result.success)
                    previous_opening = torch.where(
                        step_active, low_dim.gripper_opening, previous_opening
                    )
                    active.logical_and_(~result.terminated)
                    self._sync_for_profile()
                    timings["validation/reward_time_s"] += (
                        time.perf_counter() - started
                    )
                active.logical_and_((decision + 1) < reset.horizons)

        self._sync_for_profile()
        validation_time = time.perf_counter() - validation_started
        non_finite_events = float(nonfinite.finish())
        return ValidationRound(
            candidate_rewards=candidate_rewards.reshape(
                self.layout.groups_per_rank, group_size
            ),
            candidate_success=candidate_success.reshape(
                self.layout.groups_per_rank, group_size
            ),
            final_xy_distance=final_xy_distance.reshape(
                self.layout.groups_per_rank, group_size
            ),
            final_ee_z=final_ee_z.reshape(
                self.layout.groups_per_rank, group_size
            ),
            min_ee_z=torch.nan_to_num(
                min_ee_z, posinf=float(ceiling_z)
            ).reshape(self.layout.groups_per_rank, group_size),
            group_target_catalog_ids=reset.group_target_catalog_ids,
            group_shell_ids=reset.group_shell_ids,
            group_instruction_ids=reset.group_instruction_ids,
            metrics={
                **timings,
                "validation/time_s": float(validation_time),
                "validation/environment_actions": float(
                    sampled_actions.item()
                ),
                "validation/episodes_per_rank": float(worlds),
                "validation/grasp_contract_version": 2.0 if getattr(reset.task_state, "contact_based_grasp", False) else 1.0,
                "validation/controller_ceiling_z_m": float(ceiling_z),
                **(
                    {
                        **three_stage_count_metrics(three_stage, reset.task_state.instruction_ids, prefix="validation/three_stage_"),
                        # Episodes ended by a divergence reset. They are in the
                        # denominators above as failures; this says how many.
                        "validation/three_stage_non_finite_count": float(
                            nonfinite.live.sum().item()
                        ),
                        "validation/three_stage_non_finite_idle_worlds_count": float(
                            nonfinite.idle.sum().item()
                        ),
                        "validation/three_stage_non_finite_events_count": non_finite_events,
                        "validation/three_stage_approach_rate": float(
                            three_stage.approached.float().mean().item()
                        ),
                        "validation/three_stage_pickup_rate": float(
                            three_stage.picked_up.float().mean().item()
                        ),
                        "validation/three_stage_placement_rate": float(
                            three_stage.placed.float().mean().item()
                        ),
                        "validation/three_stage_carry_slip_rate": float(
                            three_stage.carry_slip.float().mean().item()
                        ),
                        "validation/three_stage_wrong_place_rate": float(
                            three_stage.wrong_place.float().mean().item()
                        ),
                        **{
                            f"validation/three_stage_{destination}_{name}_rate": float(
                                (achieved & destination_mask).sum().item()
                                / max(1, int(destination_mask.sum().item()))
                            )
                            for destination, instruction_name in (
                                ("plate", "put_into_plate"),
                                ("bowl", "put_into_bowl"),
                            )
                            for name, achieved in (
                                ("approach", three_stage.approached),
                                ("pickup", three_stage.picked_up),
                                ("placement", three_stage.placed),
                            )
                            for destination_mask in (
                                reset.task_state.instruction_ids
                                == int(INSTRUCTION_TO_ID[instruction_name]),
                            )
                        },
                    }
                    if self.three_stage_sparse_credit
                    else {}
                ),
            },
        )


def concatenate_collector_rounds(
    rounds: Sequence[CollectorRound],
) -> tuple[
    dict[str, Any], Any, Any, Any, Any, Any, dict[str, float], Any, Any, Any, Any
]:
    if not rounds:
        raise ValueError("At least one collector round is required.")
    import torch

    keys = tuple(rounds[0].records)
    records = {
        key: torch.cat([item.records[key] for item in rounds], dim=0)
        for key in keys
    }
    mask = torch.cat([item.loss_mask for item in rounds], dim=0)
    if "candidate_id" in records:
        offsets, total = [], 0
        for item in rounds:
            offsets.append(item.records["candidate_id"] + total)
            total += int(item.candidate_rewards.numel())
        records["candidate_id"] = torch.cat(offsets, dim=0)
    if "credit_stage" in records:
        # Rebalance after DAPO refill concatenation. Per-round balancing is not
        # sufficient when one round has placement contrast and another does
        # not; the optimizer consumes the concatenated update.
        records["loss_weight"] = stage_balanced_record_weights(
            records["credit_stage"], mask
        )
    rewards = torch.cat([item.candidate_rewards for item in rounds], dim=0)
    successes = torch.cat([item.candidate_success for item in rounds], dim=0)
    ever_grasped = (
        torch.cat([item.candidate_ever_grasped for item in rounds], dim=0)
        if all(item.candidate_ever_grasped is not None for item in rounds)
        else None
    )
    task_ids = torch.cat([item.group_instruction_ids for item in rounds], dim=0)
    shell_ids = torch.cat([item.group_shell_ids for item in rounds], dim=0)
    prelifted_groups = (
        torch.cat([item.group_prelifted for item in rounds], dim=0)
        if all(item.group_prelifted is not None for item in rounds)
        else None
    )
    caught_start_groups = (
        torch.cat([item.group_caught_start for item in rounds], dim=0)
        if all(item.group_caught_start is not None for item in rounds)
        else None
    )
    skips_approach_groups = (
        torch.cat([item.group_skips_approach for item in rounds], dim=0)
        if all(item.group_skips_approach is not None for item in rounds)
        else prelifted_groups
    )
    metrics: dict[str, float] = {}
    for key in rounds[0].metrics:
        values = [float(item.metrics.get(key, 0.0)) for item in rounds]
        is_count_or_work = (
            key.endswith("_time_s") or "actions" in key or "records" in key
            or key.endswith(("_count", "_successes", "_usable_groups", "_episodes", "/episodes"))
            or key.startswith(("successes_", "worlds_"))
            or key in {"informative_groups", "non_finite_ee_worlds", "drift_terminations",
                       "usable_groups", "degenerate_reward_groups", "post_grasp_worlds",
                       "grasp_diagnostic_observations"}
        )
        if is_count_or_work:
            metrics[key] = float(sum(values))
        else:
            metrics[key] = float(sum(values) / len(values))
    add_three_stage_rates(metrics)
    rollout_time = max(metrics.get("rollout_time_s", 0.0), 1.0e-9)
    metrics["sampled_actions_per_second"] = (
        metrics.get("sampled_environment_actions", 0.0) / rollout_time
    )
    metrics["selected_actions_per_second"] = (
        metrics.get("selected_environment_actions", 0.0) / rollout_time
    )
    metrics["trajectory_work_amplification"] = (
        metrics.get("sampled_environment_actions", 0.0)
        / max(1.0, metrics.get("selected_environment_actions", 0.0))
    )
    return (
        records,
        mask,
        rewards,
        successes,
        task_ids,
        shell_ids,
        metrics,
        prelifted_groups,
        ever_grasped,
        skips_approach_groups,
        caught_start_groups,
    )
