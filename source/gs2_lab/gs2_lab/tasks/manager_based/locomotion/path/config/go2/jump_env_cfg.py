# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 jump task configuration under waypoint-window path command."""

from dataclasses import MISSING

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg

from isaaclab.utils import configclass

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp
from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import CurriculumCfg, LocomotionPathEnvCfg, RewardsCfg

# Pre-defined robot config
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip


@configclass
class UnitreeGo2PathJumpRewardsCfg(RewardsCfg):
    """Jump rewards built on top of path-command base terms."""

    path_progress = RewTerm(
        func=mdp.path_progress_tanh,
        weight=MISSING,
        params={"command_name": "waypoint_window", "delta_s_scale": MISSING},
    )
    track_path_xy_exp = RewTerm(
        func=mdp.track_path_xy_exp,
        weight=MISSING,
        params={"command_name": "waypoint_window", "std": MISSING},
    )
    track_path_z_exp = RewTerm(
        func=mdp.track_path_z_abs_exp,
        weight=MISSING,
        params={"command_name": "waypoint_window", "std": MISSING},
    )
    track_path_heading_exp = RewTerm(
        func=mdp.track_path_heading_exp,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "std": MISSING,
            "degenerate_neutral": MISSING,
        },
    )
    path_limit_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=MISSING,
        params={"term_keys": "path_limit"},
    )

    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=MISSING)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=MISSING)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=MISSING)
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=MISSING)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=MISSING)
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=MISSING)
    joint_deviation_l1_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=MISSING,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_hip_.*"],
            ),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=MISSING,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=MISSING)

    jump_peak_height = RewTerm(
        func=mdp.jump_peak_height_tracking_exp,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "std": MISSING,
            "amp_min": MISSING,
            "phase_beta": MISSING,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "contact_force_threshold": MISSING,
            "grounded_scale": MISSING,
        },
    )
    jump_flight_full_air = RewTerm(
        func=mdp.jump_flight_full_air,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "contact_force_threshold": MISSING,
            "amp_min": MISSING,
            "phase_beta": MISSING,
        },
    )
    jump_flight_no_air_penalty = RewTerm(
        func=mdp.jump_flight_no_air_penalty,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "contact_force_threshold": MISSING,
            "amp_min": MISSING,
            "phase_beta": MISSING,
            "no_flight_penalty": MISSING,
        },
    )
    jump_takeoff_upward_velocity = RewTerm(
        func=mdp.jump_takeoff_upward_velocity,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "amp_min": MISSING,
            "phase_alpha": MISSING,
            "phase_beta": MISSING,
            "std": MISSING,
        },
    )
    jump_takeoff_tangent_speed = RewTerm(
        func=mdp.jump_takeoff_tangent_speed_tracking,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "amp_min": MISSING,
            "phase_alpha": MISSING,
            "phase_beta": MISSING,
            "std": MISSING,
            "height_ratio": MISSING,
            "gravity": MISSING,
            "ref_speed_min": MISSING,
            "ref_speed_max": MISSING,
        },
    )
    jump_non_peak_vz_penalty = RewTerm(
        func=mdp.jump_non_peak_vz_abs_penalty,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "amp_min": MISSING,
            "phase_beta": MISSING,
        },
    )
    jump_landing = RewTerm(
        func=mdp.jump_landing_stability_penalty,
        weight=MISSING,
        params={
            "command_name": "waypoint_window",
            "amp_min": MISSING,
            "phase_alpha": MISSING,
            "phase_beta": MISSING,
            "vz_tol": MISSING,
            "ang_vel_xy_scale": MISSING,
        },
    )


@configclass
class UnitreeGo2PathJumpCurriculumCfg(CurriculumCfg):
    """Jump curriculum placeholder."""

    pass


@configclass
class UnitreeGo2PathJumpEnvCfg(LocomotionPathEnvCfg):
    """Go2 path-command jump environment."""

    rewards: UnitreeGo2PathJumpRewardsCfg = UnitreeGo2PathJumpRewardsCfg()
    curriculum: UnitreeGo2PathJumpCurriculumCfg = UnitreeGo2PathJumpCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 8.0

        # Keep placeholder settings aligned with the new command naming.
        self.commands.waypoint_window.debug_vis = False
        self.commands.waypoint_window.num_waypoints = 12
        self.commands.waypoint_window.path_dt = 0.10
        self.commands.waypoint_window.waypoint_dt = 0.20
        self.commands.waypoint_window.speed_scale_range = (1.0, 1.0)
        self.commands.waypoint_window.resampling_time_range = (1e6, 1e6)
        self.commands.waypoint_window.path_duration_s_range = (8.0, 8.0)

        self.commands.waypoint_window.xy_speed_range_m_s = (0.2, 1.0)
        self.commands.waypoint_window.xy_accel_max_m_s2 = 0.8
        self.commands.waypoint_window.yaw_rate_max_rad_s = 1.2

        self.commands.waypoint_window.path_base_height_range = (0.32, 0.34)
        self.commands.waypoint_window.num_jumps = 1
        self.commands.waypoint_window.num_dips = 0
        self.commands.waypoint_window.jump_amplitude_range_m = (0.18, 0.25)
        self.commands.waypoint_window.dip_amplitude_range_m = (0.05, 0.12)
        self.commands.waypoint_window.event_sigma_s_range = (0.18, 0.20)
        self.commands.waypoint_window.event_time_range_s = (1.5, 6.5)
        self.commands.waypoint_window.degenerate_eps = 1.0e-4
        self.commands.waypoint_window.debug_path_points = 32
        self.commands.waypoint_window.debug_vis_env_limit = 32

        # Rewards.
        self.rewards.path_progress.weight = 1.0
        self.rewards.path_progress.params["delta_s_scale"] = 0.1

        self.rewards.track_path_xy_exp.weight = 0.5
        self.rewards.track_path_xy_exp.params["std"] = 0.15

        self.rewards.track_path_z_exp.weight = 0.5
        self.rewards.track_path_z_exp.params["std"] = 0.15

        self.rewards.track_path_heading_exp.weight = 0.20
        self.rewards.track_path_heading_exp.params["std"] = 0.45
        self.rewards.track_path_heading_exp.params["degenerate_neutral"] = True

        self.rewards.path_limit_termination.weight = -50.0

        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.lin_vel_z_l2.weight = 0.0
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.joint_acc_l2.weight = -1.0e-7
        self.rewards.action_rate_l2.weight = -0.005
        self.rewards.joint_torques_l2.weight = -1.0e-4
        self.rewards.joint_deviation_l1_hip.weight = -0.1
        self.rewards.feet_slide.weight = -0.1
        self.rewards.joint_pos_limits.weight = 0.0

        self.rewards.jump_peak_height.weight = 3.0
        self.rewards.jump_peak_height.params["std"] = 0.08
        self.rewards.jump_peak_height.params["amp_min"] = 0.03
        self.rewards.jump_peak_height.params["phase_beta"] = 1.0
        self.rewards.jump_peak_height.params["contact_force_threshold"] = 1.0
        self.rewards.jump_peak_height.params["grounded_scale"] = 0.0

        self.rewards.jump_flight_full_air.weight = 5.0
        self.rewards.jump_flight_full_air.params["contact_force_threshold"] = 1.0
        self.rewards.jump_flight_full_air.params["amp_min"] = 0.03
        self.rewards.jump_flight_full_air.params["phase_beta"] = 1.0

        self.rewards.jump_flight_no_air_penalty.weight = -2.0
        self.rewards.jump_flight_no_air_penalty.params["contact_force_threshold"] = 1.0
        self.rewards.jump_flight_no_air_penalty.params["amp_min"] = 0.03
        self.rewards.jump_flight_no_air_penalty.params["phase_beta"] = 1.0
        self.rewards.jump_flight_no_air_penalty.params["no_flight_penalty"] = 0.3

        self.rewards.jump_takeoff_upward_velocity.weight = 10.0
        self.rewards.jump_takeoff_upward_velocity.params["amp_min"] = 0.03
        self.rewards.jump_takeoff_upward_velocity.params["phase_alpha"] = 2.0
        self.rewards.jump_takeoff_upward_velocity.params["phase_beta"] = 1.0
        self.rewards.jump_takeoff_upward_velocity.params["std"] = 1.0

        self.rewards.jump_takeoff_tangent_speed.weight = 2.0
        self.rewards.jump_takeoff_tangent_speed.params["amp_min"] = 0.03
        self.rewards.jump_takeoff_tangent_speed.params["phase_alpha"] = 2.0
        self.rewards.jump_takeoff_tangent_speed.params["phase_beta"] = 1.0
        self.rewards.jump_takeoff_tangent_speed.params["std"] = 0.35
        self.rewards.jump_takeoff_tangent_speed.params["height_ratio"] = 0.2
        self.rewards.jump_takeoff_tangent_speed.params["gravity"] = 9.81
        self.rewards.jump_takeoff_tangent_speed.params["ref_speed_min"] = 0.0
        self.rewards.jump_takeoff_tangent_speed.params["ref_speed_max"] = 3.5

        self.rewards.jump_non_peak_vz_penalty.weight = -0.1
        self.rewards.jump_non_peak_vz_penalty.params["amp_min"] = 0.03
        self.rewards.jump_non_peak_vz_penalty.params["phase_beta"] = 3.0

        self.rewards.jump_landing.weight = -0.8
        self.rewards.jump_landing.params["amp_min"] = 0.03
        self.rewards.jump_landing.params["phase_alpha"] = 2.0
        self.rewards.jump_landing.params["phase_beta"] = 1.3
        self.rewards.jump_landing.params["vz_tol"] = 0.10
        self.rewards.jump_landing.params["ang_vel_xy_scale"] = 0.25

        # Keep existing terminations unchanged.
        self.terminations.illegal_contact.params["sensor_cfg"].body_names = (
            "base|.*_hip|.*_thigh|.*_calf|Head_upper|Head_lower"
        )
        self.terminations.illegal_contact.params["threshold"] = 1.0
        self.terminations.path_limit.params["max_xy_error"] = 2.0
        self.terminations.path_limit.params["max_z_error"] = 0.2


class UnitreeGo2PathJumpEnvCfg_PLAY(UnitreeGo2PathJumpEnvCfg):
    """Smaller play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 12.0
        self.observations.policy.enable_corruption = False
        self.commands.waypoint_window.debug_vis = True


class UnitreeGo2PathJumpEnvCfg_DEBUG(UnitreeGo2PathJumpEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0
        self.observations.policy.enable_corruption = False
        self.commands.waypoint_window.debug_vis = True
