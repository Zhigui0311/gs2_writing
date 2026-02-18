# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp

from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import set_value_after_learning_iteration, CurriculumCfg

# Curriculum schedule constants for jump command terms.
JUMP_CURRICULUM_NUM_STEPS_PER_ENV = 24
JUMP_CURRICULUM_STAGE_1_LEARNING_ITERATION = 300
JUMP_CURRICULUM_STAGE_2_LEARNING_ITERATION = 600

from .walk_env_cfg import UnitreeGo2PathWalkEnvCfg, UnitreeGo2PathWalkRewardsCfg

# PLAY curriculum override selector:
# 0 -> keep inherited command ranges
# 1 -> force stage-1 ranges
# 2 -> force stage-2 ranges
JUMP_PLAY_CURRICULUM_STAGE = 0


@configclass
class UnitreeGo2PathJumpCurriculumCfg(CurriculumCfg):
    """Jump-specific curriculum configuration."""

    jump_amplitude_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.jump_amplitude_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    jump_amplitude_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.jump_amplitude_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    event_length_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.event_length_u_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    event_length_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.event_length_u_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )


@configclass
class UnitreeGo2PathJumpRewardsCfg(UnitreeGo2PathWalkRewardsCfg):
    """Go2-specific rewards for jump path-command environments."""

    path_jump_air_time = RewTerm(
        func=mdp.path_jump_air_time_bonus,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
            "threshold": MISSING,
        },
    )
    path_jump_takeoff_bonus = RewTerm(
        func=mdp.path_jump_takeoff_bonus,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "lead_ratio": MISSING,
            "window_ratio": MISSING,
            "lin_vel_z_scale": MISSING,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    path_jump_flight_height = RewTerm(
        func=mdp.path_jump_flight_height,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "std": MISSING,
            "window_ratio": MISSING,
        },
    )
    path_jump_landing_stability = RewTerm(
        func=mdp.path_jump_landing_stability,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "window_ratio": MISSING,
            "post_ratio": MISSING,
            "lin_vel_z_scale": MISSING,
            "roll_pitch_scale": MISSING,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


@configclass
class UnitreeGo2PathJumpEnvCfg(UnitreeGo2PathWalkEnvCfg):
    """Go2 path-command jumping environment with single-jump commands."""

    rewards: UnitreeGo2PathJumpRewardsCfg = UnitreeGo2PathJumpRewardsCfg()
    curriculum: UnitreeGo2PathJumpCurriculumCfg = UnitreeGo2PathJumpCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        
        self.commands.base_path.waypoint_spacing_range_m = (0.10, 0.30)

        self.commands.base_path.endpoint_distance_range_m = (2.0, 6.0)
        self.commands.base_path.endpoint_delta_theta_deg_range = (-60.0, 60.0)
        self.commands.base_path.control_radius_ratio_range = (0.3, 0.7)
        self.commands.base_path.control_delta_theta_deg_range = (-60.0, 60.0)

        self.commands.base_path.num_jumps = 1
        self.commands.base_path.num_dips = 0
        self.commands.base_path.event_u_min = 0.25
        self.commands.base_path.event_u_max = 0.75
        # Initialize jump curriculum at stage 1.
        self.commands.base_path.jump_amplitude_range = (0.08, 0.12)
        self.commands.base_path.event_length_u_range = (0.18, 0.25)

        # Keep positive path tracking rewards and emphasize height tracking for jump traversal.
        self.rewards.path_progress.weight = 10.0
        self.rewards.path_progress.params["delta_s_scale"] = 0.02

        self.rewards.track_path_xy_exp.weight = 1.0
        self.rewards.track_path_xy_exp.params["std"] = 0.2

        self.rewards.track_path_z_exp.weight = 1.0
        self.rewards.track_path_z_exp.params["std"] = 0.05

        self.rewards.track_ref_vel_xy_exp.weight = 1.2
        self.rewards.track_ref_vel_xy_exp.params["std"] = math.sqrt(0.25)
        self.rewards.track_ref_vel_xy_exp.params["ref_step_dt"] = 0.2
        self.rewards.track_ref_vel_xy_exp.params["ref_dir_steps"] = 4

        self.rewards.track_path_heading_tangent_exp.weight = 0.3
        self.rewards.track_path_heading_tangent_exp.params["std"] = 0.5

        self.rewards.path_limit_termination.weight = -50.0

        # Jump-specific rewards.
        self.rewards.path_jump_air_time.weight = 0.12
        self.rewards.path_jump_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.path_jump_air_time.params["threshold"] = 1.0

        self.rewards.path_jump_takeoff_bonus.weight = 0.35
        self.rewards.path_jump_takeoff_bonus.params["lead_ratio"] = 0.5
        self.rewards.path_jump_takeoff_bonus.params["window_ratio"] = 0.35
        self.rewards.path_jump_takeoff_bonus.params["lin_vel_z_scale"] = 0.8

        self.rewards.path_jump_flight_height.weight = 1.0
        self.rewards.path_jump_flight_height.params["std"] = 0.08
        self.rewards.path_jump_flight_height.params["window_ratio"] = 0.5

        # Penalize unstable landing (use negative weight).
        self.rewards.path_jump_landing_stability.weight = -0.5
        self.rewards.path_jump_landing_stability.params["window_ratio"] = 0.5
        self.rewards.path_jump_landing_stability.params["post_ratio"] = 0.5
        self.rewards.path_jump_landing_stability.params["lin_vel_z_scale"] = 0.8
        self.rewards.path_jump_landing_stability.params["roll_pitch_scale"] = 0.6

        # Regularization tweaks for jump quality.
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.lin_vel_z_l2.weight = -0.5
        self.rewards.ang_vel_xy_l2.weight = -0.10
        self.rewards.joint_torques_l2.weight = -2.0e-4
        self.rewards.joint_acc_l2.weight = -2.5e-7
        self.rewards.action_rate_l2.weight = -0.02

        self.rewards.stand_still_joint_deviation.weight = -0.2
        self.rewards.stand_still_joint_deviation.params["command_name"] = "base_path"
        self.rewards.stand_still_joint_deviation.params["s_threshold_spacing_ratio"] = 2.0
        self.rewards.stand_still_joint_deviation.params["s_softness_spacing_ratio"] = 5.0
        self.rewards.stand_still_joint_deviation.params["asset_cfg"] = SceneEntityCfg("robot")

        self.rewards.feet_slide.weight = -0.8
        self.rewards.feet_slide.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.feet_slide.params["asset_cfg"] = SceneEntityCfg("robot", body_names=".*_foot")

        self.rewards.path_feet_air_time.weight = 0.8
        self.rewards.path_feet_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.path_feet_air_time.params["threshold"] = 0.5
        self.rewards.path_feet_air_time.params["s_min_spacing_ratio"] = 0.8

        #
        # Curriculum (Go2 jump): explicitly set curriculum params here.
        #
        self.curriculum.jump_amplitude_stage_1.params["modify_params"]["value"] = (0.12, 0.18)
        self.curriculum.jump_amplitude_stage_2.params["modify_params"]["value"] = (0.18, 0.24)

        self.curriculum.event_length_stage_1.params["modify_params"]["value"] = (0.18, 0.25)
        self.curriculum.event_length_stage_2.params["modify_params"]["value"] = (0.08, 0.25)

        for term_name in ("jump_amplitude_stage_1", "event_length_stage_1"):
            term = getattr(self.curriculum, term_name)
            term.params["modify_params"]["learning_iteration"] = JUMP_CURRICULUM_STAGE_1_LEARNING_ITERATION
            term.params["modify_params"]["num_steps_per_env"] = JUMP_CURRICULUM_NUM_STEPS_PER_ENV

        for term_name in ("jump_amplitude_stage_2", "event_length_stage_2"):
            term = getattr(self.curriculum, term_name)
            term.params["modify_params"]["learning_iteration"] = JUMP_CURRICULUM_STAGE_2_LEARNING_ITERATION
            term.params["modify_params"]["num_steps_per_env"] = JUMP_CURRICULUM_NUM_STEPS_PER_ENV

        self.curriculum.control_delta_theta_stage_1 = None
        self.curriculum.control_delta_theta_stage_2 = None
        self.curriculum.control_radius_ratio_stage_1 = None
        self.curriculum.control_radius_ratio_stage_2 = None
        self.curriculum.endpoint_distance_stage_1 = None
        self.curriculum.endpoint_distance_stage_2 = None
        self.curriculum.endpoint_delta_theta_stage_1 = None
        self.curriculum.endpoint_delta_theta_stage_2 = None


def _apply_jump_play_curriculum_stage(env_cfg: "UnitreeGo2PathJumpEnvCfg") -> None:
    if JUMP_PLAY_CURRICULUM_STAGE not in (0, 1, 2):
        raise ValueError(
            f"Expected JUMP_PLAY_CURRICULUM_STAGE in (0, 1, 2), got {JUMP_PLAY_CURRICULUM_STAGE}."
        )
    if JUMP_PLAY_CURRICULUM_STAGE == 0:
        return

    stage_suffix = f"stage_{JUMP_PLAY_CURRICULUM_STAGE}"
    env_cfg.commands.base_path.jump_amplitude_range = getattr(
        env_cfg.curriculum, f"jump_amplitude_{stage_suffix}"
    ).params["modify_params"]["value"]
    env_cfg.commands.base_path.event_length_u_range = getattr(
        env_cfg.curriculum, f"event_length_{stage_suffix}"
    ).params["modify_params"]["value"]


class UnitreeGo2PathJumpEnvCfg_PLAY(UnitreeGo2PathJumpEnvCfg):
    """Smaller jumping play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True
        _apply_jump_play_curriculum_stage(self)


class UnitreeGo2PathJumpEnvCfg_DEBUG(UnitreeGo2PathJumpEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True
        self.commands.base_path.debug_path_points = 201
        _apply_jump_play_curriculum_stage(self)
