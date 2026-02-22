# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp
from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import (
    CurriculumCfg,
    LocomotionPathEnvCfg,
    RewardsCfg,
    set_value_after_learning_iteration,
)

# Pre-defined robot config
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip

# Curriculum schedule constants for jump command terms.
JUMP_CURRICULUM_NUM_STEPS_PER_ENV = 24
JUMP_CURRICULUM_STAGE_1_LEARNING_ITERATION = 3000
JUMP_CURRICULUM_STAGE_2_LEARNING_ITERATION = 6000


@configclass
class UnitreeGo2PathJumpRewardsCfg(RewardsCfg):
    """Go2-specific rewards for jump path-command environments."""

    # Path backbone.
    path_progress = RewTerm(
        func=mdp.path_progress_tanh,
        weight=MISSING,
        params={"command_name": "base_path", "delta_s_scale": MISSING},
    )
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
    track_path_heading_tangent_exp = RewTerm(
        func=mdp.track_path_heading_tangent_exp,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "std": MISSING,
        },
    )
    path_limit_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=MISSING,
        params={"term_keys": "path_limit"},
    )

    # Jump takeoff atomic terms.
    jump_takeoff_lo_bonus = RewTerm(
        func=mdp.jump_takeoff_lo_bonus,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
        },
    )
    jump_crouch_prep_exp = RewTerm(
        func=mdp.jump_crouch_prep_exp,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "dz_target": MISSING,
            "sigma_dz": MISSING,
            "crouch_window_ratio": MISSING,
            "gate_eps_u": MISSING,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    jump_takeoff_vz_exp = RewTerm(
        func=mdp.jump_takeoff_vz_exp,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "v_z_target": MISSING,
            "sigma_vz": MISSING,
        },
    )
    jump_takeoff_vtangent_exp = RewTerm(
        func=mdp.jump_takeoff_vtangent_exp,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sigma_vf": MISSING,
            "v_tangent_ref_dt": MISSING,
        },
    )

    # Jump flight atomic terms.
    jump_flight_air_bonus = RewTerm(
        func=mdp.jump_flight_air_bonus,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
        },
    )
    jump_flight_height_exp = RewTerm(
        func=mdp.jump_flight_height_exp,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "h_margin": MISSING,
            "sigma_h": MISSING,
        },
    )
    jump_flight_attitude_l2 = RewTerm(
        func=mdp.jump_flight_attitude_l2,
        weight=MISSING,
        params={
            "command_name": "base_path",
        },
    )
    jump_flight_ang_vel_l2 = RewTerm(
        func=mdp.jump_flight_ang_vel_l2,
        weight=MISSING,
        params={
            "command_name": "base_path",
        },
    )

    # Jump landing atomic terms.
    jump_landing_td_bonus = RewTerm(
        func=mdp.jump_landing_td_bonus,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
        },
    )
    jump_landing_impact_l1 = RewTerm(
        func=mdp.jump_landing_impact_l1,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
        },
    )
    jump_landing_attitude_l2 = RewTerm(
        func=mdp.jump_landing_attitude_l2,
        weight=MISSING,
        params={
            "command_name": "base_path",
        },
    )

    # Anti-cheat atomic terms.
    jump_early_flight_penalty = RewTerm(
        func=mdp.jump_early_flight_penalty,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
        },
    )
    jump_noair_penalty = RewTerm(
        func=mdp.jump_noair_penalty,
        weight=MISSING,
        params={
            "command_name": "base_path",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
        },
    )

    # Regularization terms.
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=MISSING)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=MISSING)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=MISSING)
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=MISSING)
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=MISSING)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=MISSING)
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=MISSING,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING),
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
        },
    )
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


@configclass
class UnitreeGo2PathJumpCurriculumCfg(CurriculumCfg):
    """Jump-specific curriculum configuration (distance only)."""

    endpoint_distance_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.endpoint_distance_range_m",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": (0.0, 0.0), "learning_iteration": 300, "num_steps_per_env": 24},
        },
    )
    endpoint_distance_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.endpoint_distance_range_m",
            "modify_fn": set_value_after_learning_iteration,
            "modify_params": {"value": (0.4, 0.8), "learning_iteration": 600, "num_steps_per_env": 24},
        },
    )


@configclass
class UnitreeGo2PathJumpEnvCfg(LocomotionPathEnvCfg):
    """Go2 path-command jumping environment with single-jump commands."""

    rewards: UnitreeGo2PathJumpRewardsCfg = UnitreeGo2PathJumpRewardsCfg()
    curriculum: UnitreeGo2PathJumpCurriculumCfg = UnitreeGo2PathJumpCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 8.0

        # Commands (Go2 jump): explicitly set all command parameters here.
        self.commands.base_path.resampling_time_range = (1.0e9, 1.0e9)
        self.commands.base_path.debug_vis = False
        self.commands.base_path.num_waypoints = 12
        self.commands.base_path.waypoint_spacing_range_m = (0.05, 0.05)
        self.commands.base_path.endpoint_distance_range_m = (0.5, 0.6)
        self.commands.base_path.endpoint_delta_theta_deg_range = (0.0, 0.0)
        self.commands.base_path.control_radius_ratio_range = (0.5, 0.5)
        self.commands.base_path.control_delta_theta_deg_range = (0.0, 0.0)
        self.commands.base_path.arc_lut_size = 33
        self.commands.base_path.projection_anchor_count = 17
        self.commands.base_path.projection_newton_iters = 2
        self.commands.base_path.projection_eps = 1.0e-6
        self.commands.base_path.debug_path_points = 121
        self.commands.base_path.debug_vis_env_limit = 128
        self.commands.base_path.path_resample_retry_limit = 16

        self.commands.base_path.num_jumps = 1
        self.commands.base_path.num_dips = 0
        self.commands.base_path.path_base_height_range = (0.28, 0.34)
        self.commands.base_path.jump_amplitude_range = (0.18, 0.28)
        self.commands.base_path.dip_amplitude_range = (0.05, 0.14)
        self.commands.base_path.event_length_u_range = (0.8, 0.8)
        self.commands.base_path.event_u_min = 0.5
        self.commands.base_path.event_u_max = 0.5
        self.commands.base_path.event_min_separation_u = 0.15

        # Events: start near origin with zero yaw and zero velocity.
        self.events.reset_base.params["pose_range"]["x"] = (-0.05, 0.05)
        self.events.reset_base.params["pose_range"]["y"] = (-0.05, 0.05)
        self.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
        self.events.reset_base.params["velocity_range"]["x"] = (0.0, 0.0)
        self.events.reset_base.params["velocity_range"]["y"] = (0.0, 0.0)
        self.events.reset_base.params["velocity_range"]["z"] = (0.0, 0.0)
        self.events.reset_base.params["velocity_range"]["roll"] = (0.0, 0.0)
        self.events.reset_base.params["velocity_range"]["pitch"] = (0.0, 0.0)
        self.events.reset_base.params["velocity_range"]["yaw"] = (0.0, 0.0)

        # Terminations.
        self.terminations.illegal_contact.params["sensor_cfg"].body_names = (
            "base|.*_hip|.*_thigh|.*_calf"
        )
        self.terminations.illegal_contact.params["threshold"] = 5.0
        self.terminations.path_limit.params["max_xy_error"] = 0.6
        self.terminations.path_limit.params["max_z_error"] = 0.35

        # Curriculum (Go2 jump): explicitly set curriculum params here.
        self.curriculum.endpoint_distance_stage_1.params["modify_params"]["value"] = (0.5, 0.8)
        self.curriculum.endpoint_distance_stage_2.params["modify_params"]["value"] = (0.8, 1.2)

        for term_name in ("endpoint_distance_stage_1", "endpoint_distance_stage_2"):
            term = getattr(self.curriculum, term_name)
            term.params["modify_params"]["num_steps_per_env"] = JUMP_CURRICULUM_NUM_STEPS_PER_ENV

        self.curriculum.endpoint_distance_stage_1.params["modify_params"][
            "learning_iteration"
        ] = JUMP_CURRICULUM_STAGE_1_LEARNING_ITERATION
        self.curriculum.endpoint_distance_stage_2.params["modify_params"][
            "learning_iteration"
        ] = JUMP_CURRICULUM_STAGE_2_LEARNING_ITERATION

        # Rewards (Go2 jump): explicit weights/params.
        self.rewards.path_progress.weight = 1.8
        self.rewards.path_progress.params["delta_s_scale"] = 0.02

        self.rewards.track_path_xy_exp.weight = 0.1
        self.rewards.track_path_xy_exp.params["std"] = 0.2

        self.rewards.track_path_z_exp.weight = 0.25
        self.rewards.track_path_z_exp.params["std"] = 0.10

        self.rewards.track_path_heading_tangent_exp.weight = 0.1
        self.rewards.track_path_heading_tangent_exp.params["std"] = 0.5

        self.rewards.path_limit_termination.weight = -50.0

        for term_name in (
            "jump_takeoff_lo_bonus",
            "jump_flight_air_bonus",
            "jump_landing_td_bonus",
            "jump_landing_impact_l1",
            "jump_early_flight_penalty",
            "jump_noair_penalty",
        ):
            getattr(self.rewards, term_name).params["sensor_cfg"] = SceneEntityCfg(
                "contact_forces", body_names=".*_foot"
            )

        self.rewards.jump_crouch_prep_exp.params["dz_target"] = 0.15
        self.rewards.jump_crouch_prep_exp.params["sigma_dz"] = 0.15
        self.rewards.jump_crouch_prep_exp.params["crouch_window_ratio"] = 0.30
        self.rewards.jump_crouch_prep_exp.params["gate_eps_u"] = 0.03

        self.rewards.jump_takeoff_vz_exp.params["v_z_target"] = 1.0
        self.rewards.jump_takeoff_vz_exp.params["sigma_vz"] = 0.8

        self.rewards.jump_takeoff_vtangent_exp.params["sigma_vf"] = 0.4
        self.rewards.jump_takeoff_vtangent_exp.params["v_tangent_ref_dt"] = 0.2

        self.rewards.jump_flight_height_exp.params["h_margin"] = 0.03
        self.rewards.jump_flight_height_exp.params["sigma_h"] = 0.12

        # Atomic jump term weights.
        self.rewards.jump_takeoff_lo_bonus.weight = 2.0
        self.rewards.jump_crouch_prep_exp.weight = 0.20
        self.rewards.jump_takeoff_vz_exp.weight = 0.5
        self.rewards.jump_takeoff_vtangent_exp.weight = 0.6

        self.rewards.jump_flight_air_bonus.weight = 1.2
        self.rewards.jump_flight_height_exp.weight = 0.8
        self.rewards.jump_flight_attitude_l2.weight = -0.1
        self.rewards.jump_flight_ang_vel_l2.weight = -0.1

        self.rewards.jump_landing_td_bonus.weight = 0.05
        self.rewards.jump_landing_impact_l1.weight = -1.0
        self.rewards.jump_landing_attitude_l2.weight = -0.2

        self.rewards.jump_early_flight_penalty.weight = -1.2
        self.rewards.jump_noair_penalty.weight = -1.5

        # Common regularization.
        self.rewards.flat_orientation_l2.weight = -0.8
        self.rewards.lin_vel_z_l2.weight = -0.0
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.joint_torques_l2.weight = -1.0e-4
        self.rewards.joint_acc_l2.weight = -1.0e-7
        self.rewards.action_rate_l2.weight = -0.0015

        self.rewards.feet_slide.weight = -0.3
        self.rewards.feet_slide.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.feet_slide.params["asset_cfg"] = SceneEntityCfg("robot", body_names=".*_foot")

        self.rewards.stand_still_joint_deviation.weight = -0.5
        self.rewards.stand_still_joint_deviation.params["command_name"] = "base_path"
        self.rewards.stand_still_joint_deviation.params["s_threshold_spacing_ratio"] = 2.0
        self.rewards.stand_still_joint_deviation.params["s_softness_spacing_ratio"] = 5.0
        self.rewards.stand_still_joint_deviation.params["asset_cfg"] = SceneEntityCfg("robot")


class UnitreeGo2PathJumpEnvCfg_PLAY(UnitreeGo2PathJumpEnvCfg):
    """Smaller jumping play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 12.0
        self.commands.base_path.debug_vis = True
        self.commands.base_path.debug_vis_env_limit = -1


class UnitreeGo2PathJumpEnvCfg_DEBUG(UnitreeGo2PathJumpEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 64
        self.scene.env_spacing = 12.0
        self.commands.base_path.debug_vis = True
        self.commands.base_path.debug_path_points = 201
        self.commands.base_path.debug_vis_env_limit = -1

        self.commands.base_path.endpoint_distance_range_m = (0.5, 0.5)
        self.commands.base_path.event_length_u_range = (0.8, 0.8)
        self.commands.base_path.event_u_min = 0.5
        self.commands.base_path.event_u_max = 0.5
