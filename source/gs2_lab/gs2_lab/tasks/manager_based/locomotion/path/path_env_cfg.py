# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import gs2_lab.tasks.manager_based.locomotion.path.mdp as mdp


def _set_value_after_learning_iteration(
    env,
    env_ids,
    data,
    value,
    learning_iteration: int,
    num_steps_per_env: int,
):
    del env_ids, data
    num_steps = learning_iteration * num_steps_per_env
    if env.common_step_counter > num_steps:
        return value
    return mdp.modify_term_cfg.NO_CHANGE


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Base scene for path-command locomotion."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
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
    robot: ArticulationCfg = MISSING
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_path = mdp.WindowedPathCommandCfg(
        asset_name="robot",
        #
        # NOTE:
        # Keep the term definition at the base level, but leave concrete values as MISSING.
        # Task-specific configs (e.g. Go2 walk/jump) must explicitly set these fields.
        #
        resampling_time_range=MISSING,
        debug_vis=MISSING,
        num_waypoints=MISSING,
        waypoint_spacing_range_m=MISSING,
        endpoint_distance_range_m=MISSING,
        endpoint_delta_theta_deg_range=MISSING,
        control_radius_ratio_range=MISSING,
        control_delta_theta_deg_range=MISSING,
        arc_lut_size=MISSING,
        projection_anchor_count=MISSING,
        projection_newton_iters=MISSING,
        projection_eps=MISSING,
        debug_path_points=MISSING,
        debug_vis_env_limit=MISSING,
        path_resample_retry_limit=MISSING,
        num_bumps=MISSING,
        num_dips=MISSING,
        path_base_height_range=MISSING,
        bump_amplitude_range=MISSING,
        dip_amplitude_range=MISSING,
        event_length_u_range=MISSING,
        event_u_min=MISSING,
        event_u_max=MISSING,
        event_min_separation_u=MISSING,
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        path_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_path"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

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
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING), "threshold": MISSING},
    )
    path_limit = DoneTerm(
        func=mdp.path_tracking_limit,
        params={
            "command_name": "base_path",
            "max_xy_error": MISSING,
            "max_z_error": MISSING,
        },
    )


@configclass
class CurriculumCfg:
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
            "modify_fn": _set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    endpoint_distance_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.endpoint_distance_range_m",
            "modify_fn": _set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    endpoint_delta_theta_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.endpoint_delta_theta_deg_range",
            "modify_fn": _set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    endpoint_delta_theta_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.endpoint_delta_theta_deg_range",
            "modify_fn": _set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    control_delta_theta_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.control_delta_theta_deg_range",
            "modify_fn": _set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    control_delta_theta_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.control_delta_theta_deg_range",
            "modify_fn": _set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    control_radius_ratio_stage_1 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.control_radius_ratio_range",
            "modify_fn": _set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )
    control_radius_ratio_stage_2 = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "commands.base_path.control_radius_ratio_range",
            "modify_fn": _set_value_after_learning_iteration,
            "modify_params": {"value": MISSING, "learning_iteration": MISSING, "num_steps_per_env": MISSING},
        },
    )


@configclass
class LocomotionPathEnvCfg(ManagerBasedRLEnvCfg):
    """Base configuration for path-command locomotion environments."""

    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=12.0)

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()

    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt


@configclass
class LocomotionPathFlatEnvCfg(LocomotionPathEnvCfg):
    """Backward compatible alias of the generic path environment config."""

    pass
