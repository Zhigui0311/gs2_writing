# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 GapJump task configuration under waypoint-window path command."""

from dataclasses import MISSING

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp
from gs2_lab.tasks.manager_based.locomotion.path.path_env_cfg import CurriculumCfg, LocomotionPathEnvCfg, RewardsCfg
from gs2_lab.tasks.manager_based.locomotion.path.terrains import HfRingPitTerrainCfg

# Pre-defined robot config
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip


GAP_JUMP_MIXED_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.025,
    vertical_scale=0.005,
    slope_threshold=None,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.6),
        "ring_pit": HfRingPitTerrainCfg(
            proportion=0.4,
            border_width=0.25,
            ring_inner_radius_range_m=(1.0, 1.4),
            ring_width_range_m=(0.25, 0.45),
            pit_depth_range_m=(0.12, 0.22),
            ring_center_offset_xy_m=(0.0, 0.0),
        ),
    },
)


@configclass
class UnitreeGo2PathGapJumpRewardsCfg(RewardsCfg):
    """Minimal placeholder rewards focused on path tracking and regularization."""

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
    path_limit_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=MISSING,
        params={"term_keys": "path_limit"},
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=MISSING)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=MISSING)
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=MISSING)
    joint_deviation_l1_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=MISSING,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"],
            ),
        },
    )


@configclass
class UnitreeGo2PathGapJumpCurriculumCfg(CurriculumCfg):
    """GapJump curriculum placeholder."""

    pass


@configclass
class UnitreeGo2PathGapJumpEnvCfg(LocomotionPathEnvCfg):
    """Go2 path-command GapJump environment."""

    rewards: UnitreeGo2PathGapJumpRewardsCfg = UnitreeGo2PathGapJumpRewardsCfg()
    curriculum: UnitreeGo2PathGapJumpCurriculumCfg = UnitreeGo2PathGapJumpCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 8.0

        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=GAP_JUMP_MIXED_TERRAIN_CFG,
            max_init_terrain_level=GAP_JUMP_MIXED_TERRAIN_CFG.num_rows - 1,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
                project_uvw=True,
                texture_scale=(0.25, 0.25),
            ),
            debug_vis=False,
        )
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = True
        self.sim.physics_material = self.scene.terrain.physics_material

        # Commands: keep jump-style random single-event behavior for now.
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

        # Rewards: minimal placeholder set.
        self.rewards.path_progress.weight = 1.0
        self.rewards.path_progress.params["delta_s_scale"] = 0.1

        self.rewards.track_path_xy_exp.weight = 0.5
        self.rewards.track_path_xy_exp.params["std"] = 0.15

        self.rewards.track_path_z_exp.weight = 0.5
        self.rewards.track_path_z_exp.params["std"] = 0.15

        self.rewards.path_limit_termination.weight = -50.0
        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.action_rate_l2.weight = -0.005
        self.rewards.joint_torques_l2.weight = -1.0e-4
        self.rewards.joint_deviation_l1_hip.weight = -0.1

        self.terminations.illegal_contact.params["sensor_cfg"].body_names = (
            "base|.*_hip|.*_thigh|.*_calf|Head_upper|Head_lower"
        )
        self.terminations.illegal_contact.params["threshold"] = 1.0
        self.terminations.path_limit.params["max_xy_error"] = 2.0
        self.terminations.path_limit.params["max_z_error"] = 0.3


class UnitreeGo2PathGapJumpEnvCfg_PLAY(UnitreeGo2PathGapJumpEnvCfg):
    """Smaller play configuration for interactive checks."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 12.0
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.observations.policy.enable_corruption = False
        self.commands.waypoint_window.debug_vis = True


class UnitreeGo2PathGapJumpEnvCfg_DEBUG(UnitreeGo2PathGapJumpEnvCfg):
    """Debug configuration focused on command visualization."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 8
        self.scene.env_spacing = 12.0
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.observations.policy.enable_corruption = False
        self.commands.waypoint_window.debug_vis = True
