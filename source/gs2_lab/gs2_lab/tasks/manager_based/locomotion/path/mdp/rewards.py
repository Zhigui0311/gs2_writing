# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions specific to path-command locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.assets import Articulation

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import WindowedPathCommand


def _get_path_term(env: ManagerBasedRLEnv, command_name: str) -> WindowedPathCommand:
    """Get the path command term from the command manager."""
    return env.command_manager.get_term(command_name)


def path_progress_tanh(env: ManagerBasedRLEnv, command_name: str, delta_s_scale: float = 0.02) -> torch.Tensor:
    """Reward positive progress along the path using a soft saturation.

    The progress signal is provided by the command term as `progress_delta` (shape: (num_envs,)).
    We use `tanh` to avoid overly preferring rare large progress spikes over smooth and stable tracking.
    """
    if delta_s_scale <= 0.0:
        raise ValueError(f"Expected delta_s_scale > 0.0, got {delta_s_scale}.")

    term = _get_path_term(env, command_name)
    delta_s = torch.clamp(term.progress_delta, min=0.0)
    return torch.tanh(delta_s / delta_s_scale)


def track_path_xy_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Reward XY cross-track accuracy with an exponential kernel."""
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")

    term = _get_path_term(env, command_name)
    error = term.cross_track_error_xy
    return torch.exp(-torch.square(error / std))


def track_path_z_abs_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Reward absolute Z-height tracking accuracy with an exponential kernel."""
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")

    term = _get_path_term(env, command_name)
    error = term.height_error.abs()
    return torch.exp(-torch.square(error / std))


def track_ref_vel_xy_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    ref_step_dt: float,
    ref_dir_steps: int,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward XY velocity tracking to a path-derived reference velocity in world frame.

    Design note:
    - Reference speed magnitude scales linearly with per-env waypoint spacing.
    - Reference direction comes from a shorter, local front segment (`ref_dir_steps`).
    """
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")
    if ref_step_dt <= 0.0:
        raise ValueError(f"Expected ref_step_dt > 0.0, got {ref_step_dt}.")

    term = _get_path_term(env, command_name)
    num_waypoints = term.window_points_w.shape[1]
    if ref_dir_steps < 2 or ref_dir_steps > num_waypoints:
        raise ValueError(
            f"Expected ref_dir_steps in [2, {num_waypoints}], got {ref_dir_steps}."
        )

    ref_vel_norm = term.waypoint_spacing_env / ref_step_dt

    ref_vel_dir = term.window_points_w[:, ref_dir_steps - 1, :2] - term.window_points_w[:, 0, :2]
    ref_vel_dir = torch.nn.functional.normalize(ref_vel_dir, dim=1, eps=1.0e-6)
    ref_vel_w = ref_vel_norm.unsqueeze(1) * ref_vel_dir

    robot: Articulation = env.scene[asset_cfg.name]
    root_lin_vel_w = robot.data.root_lin_vel_w[:, :2]

    lin_vel_xy_err = ref_vel_w - root_lin_vel_w
    lin_vel_xy_err_norm = torch.linalg.norm(lin_vel_xy_err, dim=1)
    return torch.exp(-torch.square(lin_vel_xy_err_norm / std))


def track_path_heading_tangent_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    eps: float = 1.0e-6,
    tangent_min_norm: float = 1.0e-6,
) -> torch.Tensor:
    """Reward heading alignment with the Bezier-path tangent direction using an exponential kernel."""
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")
    if eps <= 0.0:
        raise ValueError(f"Expected eps > 0.0, got {eps}.")
    if tangent_min_norm < 0.0:
        raise ValueError(f"Expected tangent_min_norm >= 0.0, got {tangent_min_norm}.")

    term = _get_path_term(env, command_name)
    robot: Articulation = env.scene[asset_cfg.name]

    _, _, yaw = euler_xyz_from_quat(robot.data.root_quat_w)
    heading_dir = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=1)

    p0_xy, p1_xy, p2_xy = term.bezier_control_points_xy
    u_curr = torch.clamp(term.u_curr, 0.0, 1.0).unsqueeze(1)

    tangent = 2.0 * ((1.0 - u_curr) * (p1_xy - p0_xy) + u_curr * (p2_xy - p1_xy))
    tangent_norm = torch.linalg.norm(tangent, dim=1, keepdim=True)

    chord = p2_xy - p0_xy
    chord_norm = torch.linalg.norm(chord, dim=1, keepdim=True)

    tangent_dir = tangent / torch.clamp_min(tangent_norm, eps)
    chord_dir = chord / torch.clamp_min(chord_norm, eps)

    use_chord = tangent_norm.squeeze(1) < tangent_min_norm
    path_dir = torch.where(use_chord.unsqueeze(1), chord_dir, tangent_dir)

    valid_dir = torch.logical_or(~use_chord, chord_norm.squeeze(1) >= tangent_min_norm)
    alignment = torch.clamp(torch.sum(heading_dir * path_dir, dim=1), min=-1.0, max=1.0)
    error = 1.0 - alignment
    reward = torch.exp(-torch.square(error / std))
    return reward * valid_dir.to(reward.dtype)


def path_feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    s_min_spacing_ratio: float = 0.8,
) -> torch.Tensor:
    """Reward foot air-time at touchdown when the path window still requires forward travel.

    This mirrors the velocity-task air-time reward shape (can be positive or negative) while
    replacing the command-magnitude gate with a path-aware gate based on `window_arc_len_xy`.
    """
    if threshold < 0.0:
        raise ValueError(f"Expected threshold >= 0.0, got {threshold}.")
    if s_min_spacing_ratio < 0.0:
        raise ValueError(f"Expected s_min_spacing_ratio >= 0.0, got {s_min_spacing_ratio}.")

    term = _get_path_term(env, command_name)
    s_min = s_min_spacing_ratio * term.waypoint_spacing_env
    active_mask = term.window_arc_len_xy > s_min

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    return reward * active_mask.to(reward.dtype)


def path_stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    s_threshold_spacing_ratio: float = 2.0,
    s_softness_spacing_ratio: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint deviation near path completion using a path-length gate.

    Compared with the velocity-task stand-still term (gated by near-zero velocity command),
    this term is gated by path semantics: it activates when future window arc-length is small.
    This makes it a terminal-phase stabilization term instead of a full-horizon posture prior.

    - If `s_softness_spacing_ratio > 0`, use a smooth sigmoid gate.
    - Otherwise, use a hard threshold gate.
    """
    if s_threshold_spacing_ratio < 0.0:
        raise ValueError(f"Expected s_threshold_spacing_ratio >= 0.0, got {s_threshold_spacing_ratio}.")
    if s_softness_spacing_ratio < 0.0:
        raise ValueError(f"Expected s_softness_spacing_ratio >= 0.0, got {s_softness_spacing_ratio}.")

    term = _get_path_term(env, command_name)
    s_threshold = s_threshold_spacing_ratio * term.waypoint_spacing_env
    if s_softness_spacing_ratio > 0.0:
        s_softness = s_softness_spacing_ratio * term.waypoint_spacing_env
        stand_gate = torch.sigmoid((s_threshold - term.window_arc_len_xy) / torch.clamp_min(s_softness, 1.0e-6))
    else:
        stand_gate = (term.window_arc_len_xy < s_threshold).to(term.window_arc_len_xy.dtype)

    joint_deviation = mdp.joint_deviation_l1(env, asset_cfg)
    return joint_deviation * stand_gate.to(joint_deviation.dtype)


def path_jump_takeoff_bonus(
    env: ManagerBasedRLEnv,
    command_name: str,
    lead_ratio: float = 0.5,
    window_ratio: float = 0.35,
    lin_vel_z_scale: float = 0.8,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward takeoff timing: upward velocity before jump center."""
    if lead_ratio < 0.0:
        raise ValueError(f"Expected lead_ratio >= 0.0, got {lead_ratio}.")
    if window_ratio < 0.0:
        raise ValueError(f"Expected window_ratio >= 0.0, got {window_ratio}.")
    if lin_vel_z_scale <= 0.0:
        raise ValueError(f"Expected lin_vel_z_scale > 0.0, got {lin_vel_z_scale}.")

    term = _get_path_term(env, command_name)
    if not hasattr(term, "jump_active"):
        return torch.zeros(env.num_envs, device=env.device)

    command_u = term.s_curr / torch.clamp(term.path_len, min=1.0e-6)
    centers = term.z_profile_params[:, 1]
    lengths = term.z_profile_params[:, 2]
    amplitudes = term.z_profile_params[:, 0]

    u_center = centers - lead_ratio * lengths
    in_window = torch.abs(command_u - u_center) <= window_ratio * lengths
    positive_event = amplitudes > 0.0
    active_mask = torch.logical_and(term.jump_active, torch.logical_and(in_window, positive_event))

    robot: Articulation = env.scene[asset_cfg.name]
    lin_vel_z = robot.data.root_lin_vel_w[:, 2]
    vel_score = torch.clamp(lin_vel_z / lin_vel_z_scale, min=0.0)

    reward = vel_score
    return reward * active_mask.to(reward.dtype)


def path_jump_flight_height(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    window_ratio: float = 0.5,
) -> torch.Tensor:
    """Reward height tracking near the jump center."""
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")
    if window_ratio < 0.0:
        raise ValueError(f"Expected window_ratio >= 0.0, got {window_ratio}.")

    term = _get_path_term(env, command_name)
    if not hasattr(term, "jump_active"):
        return torch.zeros(env.num_envs, device=env.device)

    command_u = term.s_curr / torch.clamp(term.path_len, min=1.0e-6)
    centers = term.z_profile_params[:, 1]
    lengths = term.z_profile_params[:, 2]
    amplitudes = term.z_profile_params[:, 0]

    in_window = torch.abs(command_u - centers) <= window_ratio * lengths
    positive_event = amplitudes > 0.0
    active_mask = torch.logical_and(term.jump_active, torch.logical_and(in_window, positive_event))

    error = term.height_error.abs()
    reward = torch.exp(-torch.square(error / std))
    return reward * active_mask.to(reward.dtype)


def path_jump_landing_stability(
    env: ManagerBasedRLEnv,
    command_name: str,
    window_ratio: float = 0.5,
    post_ratio: float = 0.5,
    lin_vel_z_scale: float = 0.8,
    roll_pitch_scale: float = 0.6,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize unstable landing after the jump center.

    Returns a positive penalty term (use a negative weight in the config).
    """
    if window_ratio < 0.0:
        raise ValueError(f"Expected window_ratio >= 0.0, got {window_ratio}.")
    if post_ratio < 0.0:
        raise ValueError(f"Expected post_ratio >= 0.0, got {post_ratio}.")
    if lin_vel_z_scale <= 0.0:
        raise ValueError(f"Expected lin_vel_z_scale > 0.0, got {lin_vel_z_scale}.")
    if roll_pitch_scale <= 0.0:
        raise ValueError(f"Expected roll_pitch_scale > 0.0, got {roll_pitch_scale}.")

    term = _get_path_term(env, command_name)
    if not hasattr(term, "jump_active"):
        return torch.zeros(env.num_envs, device=env.device)

    command_u = term.s_curr / torch.clamp(term.path_len, min=1.0e-6)
    centers = term.z_profile_params[:, 1]
    lengths = term.z_profile_params[:, 2]
    amplitudes = term.z_profile_params[:, 0]

    u_center = centers + post_ratio * lengths
    in_window = torch.abs(command_u - u_center) <= window_ratio * lengths
    positive_event = amplitudes > 0.0
    active_mask = torch.logical_and(term.jump_active, torch.logical_and(in_window, positive_event))

    robot: Articulation = env.scene[asset_cfg.name]
    lin_vel_z = robot.data.root_lin_vel_w[:, 2]
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)

    vel_penalty = torch.square(lin_vel_z / lin_vel_z_scale)
    tilt_penalty = torch.square(roll / roll_pitch_scale) + torch.square(pitch / roll_pitch_scale)
    penalty = vel_penalty + tilt_penalty
    return penalty * active_mask.to(penalty.dtype)


def path_jump_air_time_bonus(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Reward simultaneous all-feet air-time during a positive jump event.

    This term is intended for jump variants. For flat walking it should remain disabled (weight=0).
    """
    term = _get_path_term(env, command_name)
    if not hasattr(term, "jump_active"):
        return torch.zeros(env.num_envs, device=env.device)

    # Activate only around the currently commanded jump segment.
    command_u = term.s_curr / torch.clamp(term.path_len, min=1.0e-6)
    centers = term.z_profile_params[:, 1]
    lengths = term.z_profile_params[:, 2]
    amplitudes = term.z_profile_params[:, 0]

    in_event = torch.abs(command_u - centers) <= 0.5 * lengths
    positive_event = amplitudes > 0.0
    active_mask = torch.logical_and(term.jump_active, torch.logical_and(in_event, positive_event))

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    contact_mag = torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1)
    max_contact = torch.max(contact_mag, dim=1)[0]
    is_contact = max_contact > threshold
    all_in_air = torch.all(~is_contact, dim=1)

    reward = env.step_dt * all_in_air.to(contact_mag.dtype)
    return reward * active_mask.to(reward.dtype)
