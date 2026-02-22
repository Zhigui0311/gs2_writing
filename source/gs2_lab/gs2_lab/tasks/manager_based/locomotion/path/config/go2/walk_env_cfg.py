# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import SceneEntityCfg

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp
from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import LocomotionPathEnvCfg, RewardsCfg, CurriculumCfg, set_value_after_learning_iteration

# Pre-defined robot config
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip

# Curriculum schedule constants shared by path-command terms.
CURRICULUM_NUM_STEPS_PER_ENV = 24
CURRICULUM_STAGE_1_LEARNING_ITERATION = 300
CURRICULUM_STAGE_2_DISTANCE_LEARNING_ITERATION = 600

# PLAY curriculum override selector:
# 0 -> keep inherited command ranges
# 1 -> force stage-1 ranges
# 2 -> force stage-2 ranges
PLAY_CURRICULUM_STAGE = 1


@configclass
class UnitreeGo2PathWalkRewardsCfg(RewardsCfg):
    """Task rewards for walking path-command environments."""
    #
    # Task terms.
    #

    # Reward forward progress with a soft saturation to avoid overly preferring speed spikes.
    path_progress = RewTerm(
        func=mdp.path_progress_tanh,
        weight=MISSING,
        params={"command_name": "base_path", "delta_s_scale": MISSING},
    )

    # Reward path-tracking accuracy with bounded positive terms.
    track_path_xy_exp = RewTerm(
        func=mdp.track_path_xy_exp,
        weight=MISSING,
        params={"command_name": "base_path", "std": MISSING},
    )
    track_path_z_exp = RewTerm(
        func=mdp.track_path_z_abs_exp,
        weight=MISSING,
        params={"command_name": "base_path", "std": MISSING},
    )
    track_ref_vel_xy_exp = RewTerm(
        func=mdp.track_ref_vel_xy_exp,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "std": MISSING,
            "ref_step_dt": MISSING,
            "ref_dir_steps": MISSING,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    track_path_heading_tangent_exp = RewTerm(
        func=mdp.track_path_heading_tangent_exp,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "std": MISSING,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # Penalize early termination when path tracking exceeds the configured limit.
    path_limit_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=MISSING,
        params={"term_keys": "path_limit"},
    )

    #
    # Regularization / style terms.
    #

    # Keep the base upright (minimize roll/pitch). This improves gait aesthetics on flat terrain.
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=MISSING)

    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=MISSING)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=MISSING)

    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=MISSING)
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=MISSING)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=MISSING)
    # Penalize joint offset only when the remaining path window is very short.
    stand_still_joint_deviation = RewTerm(
        func=mdp.path_stand_still_joint_deviation_l1,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "s_threshold_spacing_ratio": MISSING,
            "s_softness_spacing_ratio": MISSING,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Penalize feet sliding when in contact.
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=MISSING,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
        },
    )

    # Reward foot air-time at touchdown, activated only when there is enough path span ahead.
    path_feet_air_time = RewTerm(
        func=mdp.path_feet_air_time,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
            "threshold": MISSING,
            "s_min_spacing_ratio": MISSING,
        },
    )


@configclass
class UnitreeGo2PathWalkCurriculumCfg(CurriculumCfg):
    """Curriculum terms for the MDP.

    The relationship between ``num_steps`` and ``Learning Iteration`` is as follows:

    .. math::
        \\text{num\\_steps} = \\text{Learning Iteration} \\times \\text{num\\_steps\\_per\\_env}

    Where:
        * ``num_steps`` (Curriculum): The total number of ``step()`` operations (physics/decimation steps) executed by the environment.
          This corresponds to the ``common_step_counter`` in the Isaac Lab environment.
        * ``Learning Iteration``: A complete "sampling + update" cycle of the PPO algorithm.
        * ``num_steps_per_env``: The number of steps the environment runs consecutively to collect data in each iteration.
          In the configuration (e.g. ``rsl_rl_ppo_cfg.py``), this value defaults to 24.
    """

    endpoint_distance_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.endpoint_distance_range_m",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    endpoint_distance_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.endpoint_distance_range_m",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    endpoint_delta_theta_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.endpoint_delta_theta_deg_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    endpoint_delta_theta_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.endpoint_delta_theta_deg_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    control_delta_theta_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.control_delta_theta_deg_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    control_delta_theta_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.control_delta_theta_deg_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    control_radius_ratio_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.control_radius_ratio_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    control_radius_ratio_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.control_radius_ratio_range",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )


@configclass
class UnitreeGo2PathWalkEnvCfg(LocomotionPathEnvCfg):
    """Go2 path-command walking environment."""

    rewards: UnitreeGo2PathWalkRewardsCfg = UnitreeGo2PathWalkRewardsCfg()
    curriculum: UnitreeGo2PathWalkCurriculumCfg = UnitreeGo2PathWalkCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        from isaaclab.managers import SceneEntityCfg

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 14.0

        #
        # Commands (Go2 walk): explicitly set all command parameters here.
        #

        # Keep one path for a full episode by default.
        self.commands.base_path.resampling_time_range = (1.0e9, 1.0e9)
        self.commands.base_path.debug_vis = False
        self.commands.base_path.num_waypoints = 12
        self.commands.base_path.waypoint_spacing_range_m = (0.02, 0.40)
        self.commands.base_path.endpoint_distance_range_m = (0.0, 2.0)
        self.commands.base_path.endpoint_delta_theta_deg_range = (-45.0, 45.0)
        self.commands.base_path.control_radius_ratio_range = (0.3, 0.7)
        self.commands.base_path.control_delta_theta_deg_range = (-45.0, 45.0)
        self.commands.base_path.arc_lut_size = 33
        self.commands.base_path.projection_anchor_count = 17
        self.commands.base_path.projection_newton_iters = 2
        self.commands.base_path.projection_eps = 1.0e-6
        self.commands.base_path.debug_path_points = 121
        self.commands.base_path.debug_vis_env_limit = 128
        self.commands.base_path.path_resample_retry_limit = 16

        self.commands.base_path.num_jumps = 0
        self.commands.base_path.num_dips = 0
        self.commands.base_path.path_base_height_range = (0.28, 0.34)
        self.commands.base_path.jump_amplitude_range = (0.12, 0.18)
        self.commands.base_path.dip_amplitude_range = (0.05, 0.14)
        self.commands.base_path.event_length_u_range = (0.10, 0.20)
        self.commands.base_path.event_u_min = 0.25
        self.commands.base_path.event_u_max = 0.75
        self.commands.base_path.event_min_separation_u = 0.15

        self.curriculum.endpoint_distance_stage_1.params["modify_params"]["value"] = (0.0, 4.0)
        self.curriculum.endpoint_distance_stage_2.params["modify_params"]["value"] = (0.0, 6.0)
        
        self.curriculum.endpoint_delta_theta_stage_1.params["modify_params"]["value"] = (-90.0, 90.0)
        self.curriculum.endpoint_delta_theta_stage_2.params["modify_params"]["value"] = (-180.0, 180.0)
        
        self.curriculum.control_radius_ratio_stage_1.params["modify_params"]["value"] = (0.25, 0.75)
        self.curriculum.control_radius_ratio_stage_2.params["modify_params"]["value"] = (0.2, 0.80)
        
        self.curriculum.control_delta_theta_stage_1.params["modify_params"]["value"] = (-90.0, 90.0)
        self.curriculum.control_delta_theta_stage_2.params["modify_params"]["value"] = (-180.0, 180.0)
        
        
        self.curriculum.endpoint_distance_stage_1.params["modify_params"]["learning_iteration"] = (
            CURRICULUM_STAGE_1_LEARNING_ITERATION
        )
        self.curriculum.endpoint_distance_stage_1.params["modify_params"]["num_steps_per_env"] = (
            CURRICULUM_NUM_STEPS_PER_ENV
        )
        self.curriculum.endpoint_distance_stage_2.params["modify_params"]["learning_iteration"] = (
            CURRICULUM_STAGE_2_DISTANCE_LEARNING_ITERATION
        )
        self.curriculum.endpoint_distance_stage_2.params["modify_params"]["num_steps_per_env"] = (
            CURRICULUM_NUM_STEPS_PER_ENV
        )

        self.curriculum.endpoint_delta_theta_stage_1.params["modify_params"]["learning_iteration"] = (
            CURRICULUM_STAGE_1_LEARNING_ITERATION
        )
        self.curriculum.endpoint_delta_theta_stage_1.params["modify_params"]["num_steps_per_env"] = (
            CURRICULUM_NUM_STEPS_PER_ENV
        )
        self.curriculum.endpoint_delta_theta_stage_2.params["modify_params"]["learning_iteration"] = (
            CURRICULUM_STAGE_2_DISTANCE_LEARNING_ITERATION
        )
        self.curriculum.endpoint_delta_theta_stage_2.params["modify_params"]["num_steps_per_env"] = (
            CURRICULUM_NUM_STEPS_PER_ENV
        )

        self.curriculum.control_delta_theta_stage_1.params["modify_params"]["learning_iteration"] = (
            CURRICULUM_STAGE_1_LEARNING_ITERATION
        )
        self.curriculum.control_delta_theta_stage_1.params["modify_params"]["num_steps_per_env"] = (
            CURRICULUM_NUM_STEPS_PER_ENV
        )
        self.curriculum.control_delta_theta_stage_2.params["modify_params"]["learning_iteration"] = (
            CURRICULUM_STAGE_2_DISTANCE_LEARNING_ITERATION
        )
        self.curriculum.control_delta_theta_stage_2.params["modify_params"]["num_steps_per_env"] = (
            CURRICULUM_NUM_STEPS_PER_ENV
        )


        self.curriculum.control_radius_ratio_stage_1.params["modify_params"]["learning_iteration"] = (
            CURRICULUM_STAGE_1_LEARNING_ITERATION
        )
        self.curriculum.control_radius_ratio_stage_1.params["modify_params"]["num_steps_per_env"] = (
            CURRICULUM_NUM_STEPS_PER_ENV
        )
        self.curriculum.control_radius_ratio_stage_2.params["modify_params"]["learning_iteration"] = (
            CURRICULUM_STAGE_2_DISTANCE_LEARNING_ITERATION
        )
        self.curriculum.control_radius_ratio_stage_2.params["modify_params"]["num_steps_per_env"] = (
            CURRICULUM_NUM_STEPS_PER_ENV
        )

        #
        # Rewards (Go2 walk): explicitly set all weights/params here.
        #

        # -- task
        self.rewards.path_progress.weight = 10.0
        self.rewards.path_progress.params["delta_s_scale"] = 0.02

        self.rewards.track_path_xy_exp.weight = 0.2
        self.rewards.track_path_xy_exp.params["std"] = 0.2

        self.rewards.track_path_z_exp.weight = 0.2
        self.rewards.track_path_z_exp.params["std"] = 0.05

        self.rewards.track_ref_vel_xy_exp.weight = 1.0
        self.rewards.track_ref_vel_xy_exp.params["std"] = math.sqrt(0.25)
        self.rewards.track_ref_vel_xy_exp.params["ref_step_dt"] = 0.2
        self.rewards.track_ref_vel_xy_exp.params["ref_dir_steps"] = 4

        self.rewards.track_path_heading_tangent_exp.weight = 0.2
        self.rewards.track_path_heading_tangent_exp.params["std"] = 0.5
        
        self.rewards.path_limit_termination.weight = -50.0

        # -- regularization / style
        self.rewards.flat_orientation_l2.weight = -2.5

        self.rewards.lin_vel_z_l2.weight = -1.0

        self.rewards.ang_vel_xy_l2.weight = -0.10

        self.rewards.joint_torques_l2.weight = -2.0e-4

        self.rewards.joint_acc_l2.weight = -2.5e-7

        self.rewards.action_rate_l2.weight = -0.02

        self.rewards.stand_still_joint_deviation.weight = -0.5
        self.rewards.stand_still_joint_deviation.params["command_name"] = "base_path"
        self.rewards.stand_still_joint_deviation.params["s_threshold_spacing_ratio"] = 2.0
        self.rewards.stand_still_joint_deviation.params["s_softness_spacing_ratio"] = 5.0
        self.rewards.stand_still_joint_deviation.params["asset_cfg"] = SceneEntityCfg("robot")

        self.rewards.feet_slide.weight = -0.5
        self.rewards.feet_slide.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.feet_slide.params["asset_cfg"] = SceneEntityCfg("robot", body_names=".*_foot")

        self.rewards.path_feet_air_time.weight = 0.8
        self.rewards.path_feet_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.path_feet_air_time.params["threshold"] = 0.5
        self.rewards.path_feet_air_time.params["s_min_spacing_ratio"] = 0.8


        #
        # Terminations (Go2 walk): explicitly set termination params here.
        #

        self.terminations.illegal_contact.params["sensor_cfg"].body_names = (
            "base|.*_hip|.*_thigh|.*_calf|Head_upper|Head_lower"
        )
        self.terminations.illegal_contact.params["threshold"] = 1.0

        self.terminations.path_limit.params["max_xy_error"] = 0.5
        # Increased z_error threshold to 0.20m to avoid false positives at reset.
        # Robot default root height is ~0.40m, while path base height is sampled in [0.28, 0.34]m.
        # Max initial error could be |0.40 - 0.28| = 0.12m. Previous threshold 0.15m was too tight.
        self.terminations.path_limit.params["max_z_error"] = 0.20


def _apply_walk_play_curriculum_stage(env_cfg: "UnitreeGo2PathWalkEnvCfg") -> None:
    if PLAY_CURRICULUM_STAGE not in (0, 1, 2):
        raise ValueError(f"Expected PLAY_CURRICULUM_STAGE in (0, 1, 2), got {PLAY_CURRICULUM_STAGE}.")
    if PLAY_CURRICULUM_STAGE == 0:
        return

    stage_suffix = f"stage_{PLAY_CURRICULUM_STAGE}"
    env_cfg.commands.base_path.endpoint_distance_range_m = getattr(
        env_cfg.curriculum, f"endpoint_distance_{stage_suffix}"
    ).params["modify_params"]["value"]
    env_cfg.commands.base_path.endpoint_delta_theta_deg_range = getattr(
        env_cfg.curriculum, f"endpoint_delta_theta_{stage_suffix}"
    ).params["modify_params"]["value"]
    env_cfg.commands.base_path.control_radius_ratio_range = getattr(
        env_cfg.curriculum, f"control_radius_ratio_{stage_suffix}"
    ).params["modify_params"]["value"]
    env_cfg.commands.base_path.control_delta_theta_deg_range = getattr(
        env_cfg.curriculum, f"control_delta_theta_{stage_suffix}"
    ).params["modify_params"]["value"]


class UnitreeGo2PathWalkEnvCfg_PLAY(UnitreeGo2PathWalkEnvCfg):
    """Smaller play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 32
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True
        _apply_walk_play_curriculum_stage(self)


class UnitreeGo2PathWalkEnvCfg_DEBUG(UnitreeGo2PathWalkEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True
        self.commands.base_path.debug_path_points = 201
        _apply_walk_play_curriculum_stage(self)
