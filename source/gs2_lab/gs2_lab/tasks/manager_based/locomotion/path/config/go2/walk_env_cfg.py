# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import LocomotionPathEnvCfg, RewardsCfg

# Pre-defined robot config
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip

# Curriculum schedule constants shared by path-command terms.
CURRICULUM_NUM_STEPS_PER_ENV = 24
CURRICULUM_STAGE_1_LEARNING_ITERATION = 1500
CURRICULUM_STAGE_2_DISTANCE_LEARNING_ITERATION = 3000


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

        self.actions.joint_pos.scale = 0.25

        #
        # Commands (Go2 walk): explicitly set all command parameters here.
        #

        # Keep one path for a full episode by default.
        self.commands.base_path.resampling_time_range = (1.0e9, 1.0e9)
        self.commands.base_path.debug_vis = False
        self.commands.base_path.num_waypoints = 12
        self.commands.base_path.waypoint_spacing = 0.10
        self.commands.base_path.endpoint_distance_range_m = (0.0, 1.0)
        self.commands.base_path.endpoint_delta_theta_deg_range = (-10.0, 10.0)
        self.commands.base_path.control_radius_ratio_range = (0.3, 0.7)
        self.commands.base_path.control_delta_theta_deg_range = (-10.0, 10.0)
        self.commands.base_path.arc_lut_size = 33
        self.commands.base_path.projection_anchor_count = 17
        self.commands.base_path.projection_newton_iters = 2
        self.commands.base_path.projection_eps = 1.0e-6
        self.commands.base_path.debug_path_points = 121
        self.commands.base_path.debug_vis_env_limit = 16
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

        self.curriculum.endpoint_distance_stage_1.params["modify_params"]["value"] = (0.5, 2.0)
        self.curriculum.endpoint_distance_stage_2.params["modify_params"]["value"] = (1.0, 4.0)
        
        self.curriculum.endpoint_delta_theta_stage_1.params["modify_params"]["value"] = (-45.0, 45.0)
        self.curriculum.endpoint_delta_theta_stage_2.params["modify_params"]["value"] = (-70.0, 70.0)
        
        self.curriculum.control_radius_ratio_stage_1.params["modify_params"]["value"] = (0.25, 0.75)
        self.curriculum.control_radius_ratio_stage_2.params["modify_params"]["value"] = (0.2, 0.80)
        
        self.curriculum.control_delta_theta_stage_1.params["modify_params"]["value"] = (-25.0, 25.0)
        self.curriculum.control_delta_theta_stage_2.params["modify_params"]["value"] = (-45.0, 45.0)
        
        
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
        self.rewards.path_progress.weight = 5.0
        self.rewards.path_progress.params["delta_s_scale"] = 0.02

        self.rewards.track_path_xy_exp.weight = 0.1
        self.rewards.track_path_xy_exp.params["std"] = 0.01

        self.rewards.track_path_z_exp.weight = 0.1
        self.rewards.track_path_z_exp.params["std"] = 0.01

        self.rewards.start_tangent_vel_align.weight = 1.0
        self.rewards.start_tangent_vel_align.params["num_fit_points"] = 4
        self.rewards.start_tangent_vel_align.params["min_speed"] = 0.10

        # -- regularization / style
        self.rewards.flat_orientation_l2.weight = -2.5

        self.rewards.lin_vel_z_l2.weight = -1.0

        self.rewards.ang_vel_xy_l2.weight = -0.10

        self.rewards.joint_torques_l2.weight = -2.0e-4

        self.rewards.joint_acc_l2.weight = -2.5e-7

        self.rewards.action_rate_l2.weight = -0.02

        self.rewards.feet_slide.weight = -0.5
        self.rewards.feet_slide.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.feet_slide.params["asset_cfg"] = SceneEntityCfg("robot", body_names=".*_foot")

        # self.rewards.feet_air_time.weight = 0.25
        # self.rewards.feet_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        # self.rewards.feet_air_time.params["threshold"] = 0.5

        #
        # Terminations (Go2 walk): explicitly set termination params here.
        #

        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"
        self.terminations.base_contact.params["threshold"] = 1.0

        self.terminations.path_limit.params["max_xy_error"] = 0.80
        # Increased z_error threshold to 0.20m to avoid false positives at reset.
        # Robot default root height is ~0.40m, while path base height is sampled in [0.28, 0.34]m.
        # Max initial error could be |0.40 - 0.28| = 0.12m. Previous threshold 0.15m was too tight.
        self.terminations.path_limit.params["max_z_error"] = 0.20


class UnitreeGo2PathWalkEnvCfg_PLAY(UnitreeGo2PathWalkEnvCfg):
    """Smaller play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True


class UnitreeGo2PathWalkEnvCfg_DEBUG(UnitreeGo2PathWalkEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0

        self.observations.policy.enable_corruption = False
        self.commands.base_path.debug_vis = True
        self.commands.base_path.debug_path_points = 201
