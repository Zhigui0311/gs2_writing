# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

import math

from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import LocomotionPathEnvCfg, RewardsCfg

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
    pass


@configclass
class UnitreeGo2PathWalkEnvCfg(LocomotionPathEnvCfg):
    """Go2 path-command walking environment."""

    rewards: UnitreeGo2PathWalkRewardsCfg = UnitreeGo2PathWalkRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        from isaaclab.managers import SceneEntityCfg

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # self.scene.robot.init_state.joint_pos = {
        #     ".*L_hip_joint": 0.1,
        #     ".*R_hip_joint": -0.1,
        #     "F[L,R]_thigh_joint": 0.8,
        #     "R[L,R]_thigh_joint": 1.0,
        #     "F[L,R]_calf_joint": -1.8,
        #     "R[L,R]_calf_joint": -1.2,
        # }

        self.actions.joint_pos.scale = 0.25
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

        self.commands.base_path.num_bumps = 0
        self.commands.base_path.num_dips = 0
        self.commands.base_path.path_base_height_range = (0.28, 0.34)
        self.commands.base_path.bump_amplitude_range = (0.20, 0.30)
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

        self.rewards.track_path_heading_tangent_exp.weight = 0.1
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

        self.rewards.path_feet_air_time.weight = 0.3
        self.rewards.path_feet_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.path_feet_air_time.params["threshold"] = 0.5
        self.rewards.path_feet_air_time.params["s_min_spacing_ratio"] = 0.8

        #
        # Terminations (Go2 walk): explicitly set termination params here.
        #

        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"
        self.terminations.base_contact.params["threshold"] = 1.0

        self.terminations.path_limit.params["max_xy_error"] = 0.5
        # Increased z_error threshold to 0.20m to avoid false positives at reset.
        # Robot default root height is ~0.40m, while path base height is sampled in [0.28, 0.34]m.
        # Max initial error could be |0.40 - 0.28| = 0.12m. Previous threshold 0.15m was too tight.
        self.terminations.path_limit.params["max_z_error"] = 0.20


class UnitreeGo2PathWalkEnvCfg_PLAY(UnitreeGo2PathWalkEnvCfg):
    """Smaller play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 32
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True

        if PLAY_CURRICULUM_STAGE not in (0, 1, 2):
            raise ValueError(
                f"Expected PLAY_CURRICULUM_STAGE in (0, 1, 2), got {PLAY_CURRICULUM_STAGE}."
            )
        if PLAY_CURRICULUM_STAGE == 0:
            return

        stage_suffix = f"stage_{PLAY_CURRICULUM_STAGE}"
        self.commands.base_path.endpoint_distance_range_m = getattr(
            self.curriculum, f"endpoint_distance_{stage_suffix}"
        ).params["modify_params"]["value"]
        self.commands.base_path.endpoint_delta_theta_deg_range = getattr(
            self.curriculum, f"endpoint_delta_theta_{stage_suffix}"
        ).params["modify_params"]["value"]
        self.commands.base_path.control_radius_ratio_range = getattr(
            self.curriculum, f"control_radius_ratio_{stage_suffix}"
        ).params["modify_params"]["value"]
        self.commands.base_path.control_delta_theta_deg_range = getattr(
            self.curriculum, f"control_delta_theta_{stage_suffix}"
        ).params["modify_params"]["value"]


class UnitreeGo2PathWalkEnvCfg_DEBUG(UnitreeGo2PathWalkEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True
        self.commands.base_path.debug_path_points = 201
