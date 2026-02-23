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

    from .commands import WaypointWindowCommand


def _get_path_term(env: ManagerBasedRLEnv, command_name: str) -> WaypointWindowCommand:
    """Get the path command term from the command manager."""
    return env.command_manager.get_term(command_name)


def _get_jump_phase_params(
    env: ManagerBasedRLEnv, command_name: str
) -> tuple[WaypointWindowCommand, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get common jump-phase parameters from the path command term.

    Returns:
        A tuple containing:
        - term: The path command term.
        - u_t: Current path progress in [0, 1].
        - u_c: Center of the jump event in 'u' space.
        - l_u: Length of the jump event in 'u' space.
        - jump_active: Boolean mask indicating if a jump is active.
    """
    term = _get_path_term(env, command_name)
    u_t = torch.clamp(term.u_curr, 0.0, 1.0)
    u_c = term.z_profile_params[:, 1]
    l_u = torch.clamp_min(term.z_profile_params[:, 2], 1.0e-6)
    jump_active = term.jump_active
    return term, u_t, u_c, l_u, jump_active


def _smooth_step(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Smooth step used by phase gates."""
    if eps <= 0.0:
        raise ValueError(f"Expected eps > 0.0, got {eps}.")
    return 0.5 * (1.0 + torch.tanh(x / eps))


def _compute_jump_phase_gates(
    u_t: torch.Tensor, u_c: torch.Tensor, l_u: torch.Tensor, gate_eps_u: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute phase gates for jump events using path progress u.

    Divides the jump event into four phases: pre-jump, takeoff, flight, and post-jump.
    Each gate is a smooth function of the current path progress u_t.

    Args:
        u_t: Current path progress in [0, 1], shape (num_envs,).
        u_c: Center of the jump event in u-space, shape (num_envs,).
        l_u: Length of the jump event in u-space, shape (num_envs,).
        gate_eps_u: Smoothness parameter for phase gate transitions.

    Returns:
        A tuple of four phase gates, each with shape (num_envs,):
        - g_pre: Pre-jump phase (before takeoff).
        - g_to: Takeoff phase (leading up to flight).
        - g_fl: Flight phase (airborne).
        - g_post: Post-jump phase (after landing).
    """
    # Compute jump event boundaries
    half_len = 0.5 * torch.clamp_min(l_u, 1.0e-6)
    left = u_c - half_len   # Takeoff start
    right = u_c + half_len  # Flight end

    # Smooth step functions at key points
    s_left = _smooth_step(u_t - left, gate_eps_u)    # Transition at left boundary
    s_center = _smooth_step(u_t - u_c, gate_eps_u)   # Transition at center
    s_right = _smooth_step(u_t - right, gate_eps_u)  # Transition at right boundary

    # Compose phase gates from smooth steps
    g_pre = 1.0 - s_left                    # Active before jump event
    g_to = s_left * (1.0 - s_center)        # Active during takeoff
    g_fl = s_center * (1.0 - s_right)       # Active during flight
    g_post = s_right                        # Active after landing
    return g_pre, g_to, g_fl, g_post


def _compute_crouch_window_gate(
    u_t: torch.Tensor, u_c: torch.Tensor, l_u: torch.Tensor, crouch_window_ratio: float, gate_eps_u: float
) -> torch.Tensor:
    """Compute a pre-takeoff crouch gate over a finite window in u-space.

    The crouch window ends at the jump left boundary and extends backward by
    ``crouch_window_ratio * l_u``:
        u_left = u_c - 0.5 * l_u
        u_start = u_left - crouch_window_ratio * l_u

    Gate:
        g_crouch = S(u_t - u_start) * (1 - S(u_t - u_left))
    """
    if crouch_window_ratio <= 0.0:
        raise ValueError(f"Expected crouch_window_ratio > 0.0, got {crouch_window_ratio}.")

    l_u = torch.clamp_min(l_u, 1.0e-6)
    u_left = u_c - 0.5 * l_u
    u_start = u_left - crouch_window_ratio * l_u
    s_start = _smooth_step(u_t - u_start, gate_eps_u)
    s_left = _smooth_step(u_t - u_left, gate_eps_u)
    return s_start * (1.0 - s_left)


def _compute_contact_events(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute full-flight, lift-off, and touchdown events from contact sensor time-state.

    Returns:
        A tuple containing:
        - f: A boolean tensor of shape (num_envs,) indicating if the robot is in flight (no contact).
        - lo: A boolean tensor of shape (num_envs,) indicating a lift-off event in the current step.
        - td: A boolean tensor of shape (num_envs,) indicating a touchdown event in the current step.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # Check if bodies are currently in contact (contact time > 0)
    in_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    # Count active contacts per environment
    c_curr = torch.sum(in_contact.int(), dim=1)
    # Flight (F): True if zero contacts
    f = c_curr == 0

    # Compute transition events for the current step
    first_air = contact_sensor.compute_first_air(env.step_dt)[:, sensor_cfg.body_ids]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]

    # Lift-off (LO): Currently in flight (f) AND at least one body just entered air
    lo = torch.logical_and(f, torch.any(first_air, dim=1))
    # Touchdown (TD): Currently not in flight (~f) AND at least one body just contacted
    td = torch.logical_and(~f, torch.any(first_contact, dim=1))
    return f, lo, td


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
    replacing the command-magnitude gate with a path-aware gate based on `window_arc_len`.
    """
    if threshold < 0.0:
        raise ValueError(f"Expected threshold >= 0.0, got {threshold}.")
    if s_min_spacing_ratio < 0.0:
        raise ValueError(f"Expected s_min_spacing_ratio >= 0.0, got {s_min_spacing_ratio}.")

    term = _get_path_term(env, command_name)
    s_min = s_min_spacing_ratio * term.waypoint_spacing_env
    active_mask = term.window_arc_len > s_min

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
        stand_gate = torch.sigmoid((s_threshold - term.window_arc_len) / torch.clamp_min(s_softness, 1.0e-6))
    else:
        stand_gate = (term.window_arc_len < s_threshold).to(term.window_arc_len.dtype)

    joint_deviation = mdp.joint_deviation_l1(env, asset_cfg)
    return joint_deviation * stand_gate.to(joint_deviation.dtype)


def jump_takeoff_lo_bonus(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    gate_eps_u: float = 0.03,
) -> torch.Tensor:
    """Takeoff lift-off bonus: g_to * LO."""
    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    _, g_to, _, _ = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)
    _, lo, _ = _compute_contact_events(env, sensor_cfg)
    reward = g_to * lo.to(g_to.dtype)
    return reward * jump_active.to(reward.dtype)


def jump_crouch_prep_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    dz_target: float,
    sigma_dz: float,
    crouch_window_ratio: float = 0.30,
    gate_eps_u: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Pre-takeoff crouch shaping reward.

    This reward encourages a moderate downward preload before takeoff by matching
    the base downward offset against a target inside a finite pre-takeoff window:

        dz = max(z_ref - z, 0)
        r = g_crouch * exp(-((dz - dz_target) / sigma_dz)^2) * I[jump_active]
    """
    if dz_target < 0.0:
        raise ValueError(f"Expected dz_target >= 0.0, got {dz_target}.")
    if sigma_dz <= 0.0:
        raise ValueError(f"Expected sigma_dz > 0.0, got {sigma_dz}.")

    term, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    g_crouch = _compute_crouch_window_gate(
        u_t=u_t,
        u_c=u_c,
        l_u=l_u,
        crouch_window_ratio=crouch_window_ratio,
        gate_eps_u=gate_eps_u,
    )

    robot: Articulation = env.scene[asset_cfg.name]
    z = robot.data.root_pos_w[:, 2]
    z_ref = term.window_points_w[:, 0, 2]
    dz = torch.clamp(z_ref - z, min=0.0)

    reward = g_crouch * torch.exp(-torch.square((dz - dz_target) / sigma_dz))
    return reward * jump_active.to(reward.dtype)


def jump_takeoff_vz_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    v_z_target: float,
    sigma_vz: float,
    gate_eps_u: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Takeoff vertical speed tracking.

    This is a *shaping* reward that encourages the robot to achieve a desired vertical
    takeoff speed during the takeoff window of a commanded jump event:

        r = g_to(u_t) * exp(-((v_z - v_z_target) / sigma_vz)^2) * I[jump_active]

    where:
    - ``g_to(u_t)`` is a smooth gate that activates only in the *takeoff* phase of the jump
      (derived from ``WaypointWindowCommand.z_profile_params = [A, u_c, L_u]``).
    - ``I[jump_active]`` ensures this term is zero for paths without a jump event.
    - ``v_z`` is the base linear velocity in world frame (m/s), i.e. ``root_lin_vel_w[:, 2]``.

    Design notes (why ``v_z_target`` is a hyper-parameter, not computed from the command):
    - The path command provides geometry (e.g. jump amplitude ``A`` and event extent in ``u``),
      but it does not define a unique time parameterization (i.e. it does not provide ``du/dt``).
      Without an explicit time scale, a "command-derived" vertical speed target is under-determined.
    - In this implementation, ``v_z_target`` is intentionally treated as an *actionable takeoff impulse*
      target: a single, task-level knob that sets how aggressively the robot should push upward.
      It can be tuned to work well with the chosen flight-height shaping (e.g. ``h_margin``) and
      the robot's dynamics.
    - A useful sanity check for tuning: in a simple ballistic approximation, a takeoff speed
      ``v_z_target`` corresponds to a peak height gain of approximately ``v_z_target^2 / (2 g)``.
      This is only a rough intuition (real motion is not pure ballistic), but helps relate
      ``v_z_target`` to desired clearance.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the command term (e.g. ``"waypoint_window"``).
        v_z_target: Desired vertical takeoff speed in world frame (m/s).
        sigma_vz: Standard deviation of the exponential kernel (m/s). Smaller values enforce
            tighter tracking around ``v_z_target``.
        gate_eps_u: Smoothness (in ``u`` units) for phase gates.
        asset_cfg: Scene entity configuration for the robot articulation.

    Returns:
        Reward tensor of shape ``(num_envs,)``.
    """
    if sigma_vz <= 0.0:
        raise ValueError(f"Expected sigma_vz > 0.0, got {sigma_vz}.")

    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    _, g_to, _, _ = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)

    robot: Articulation = env.scene[asset_cfg.name]
    # Base linear velocity in world frame; vertical axis is +Z (m/s).
    v_z = robot.data.root_lin_vel_w[:, 2]
    reward = g_to * torch.exp(-torch.square((v_z - v_z_target) / sigma_vz))
    return reward * jump_active.to(reward.dtype)


def jump_takeoff_vtangent_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma_vf: float,
    v_tangent_ref_dt: float,
    gate_eps_u: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Takeoff tangential (path-tangent) speed tracking.

    The "tangent" direction is defined by the local path segment from the first waypoint to the second
    waypoint. We reward matching the robot's XY velocity projected onto that unit tangent direction:

        v_tangent = <v_xy, t_hat>
        v_tangent_target = waypoint_spacing_env / v_tangent_ref_dt
        r = g_to * exp(-((v_tangent - v_tangent_target) / sigma_vf)^2) * I[jump_active]

    Note:
        This term only constrains the tangential component along the path direction (a scalar), not the full XY
        velocity.
    """
    if sigma_vf <= 0.0:
        raise ValueError(f"Expected sigma_vf > 0.0, got {sigma_vf}.")
    if v_tangent_ref_dt <= 0.0:
        raise ValueError(f"Expected v_tangent_ref_dt > 0.0, got {v_tangent_ref_dt}.")

    term, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    _, g_to, _, _ = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)

    eps = 1.0e-6
    if term.window_points_w.shape[1] < 2:
        raise ValueError(f"Expected at least 2 waypoints, got {term.window_points_w.shape[1]}.")

    robot: Articulation = env.scene[asset_cfg.name]
    tangent = term.window_points_w[:, 1, :2] - term.window_points_w[:, 0, :2]
    tangent_norm = torch.linalg.norm(tangent, dim=1, keepdim=True)
    tangent_dir = tangent / torch.clamp_min(tangent_norm, eps)
    valid = tangent_norm.squeeze(1) >= eps
    tangent_xy = torch.where(valid.unsqueeze(1), tangent_dir, torch.zeros_like(tangent_dir))

    v_tangent = torch.sum(robot.data.root_lin_vel_w[:, :2] * tangent_xy, dim=1)
    v_tangent_target = term.waypoint_spacing_env / v_tangent_ref_dt

    reward = g_to * torch.exp(-torch.square((v_tangent - v_tangent_target) / sigma_vf))
    return reward * jump_active.to(reward.dtype)


def jump_flight_air_bonus(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    gate_eps_u: float = 0.03,
) -> torch.Tensor:
    """Flight air bonus: reward being airborne during the jump flight phase.

    Reward formulation: r = g_fl * F
    - g_fl: flight phase gate (active between takeoff and landing windows)
    - F: flight indicator (True when no body parts contact ground)
    """
    # Get jump phase params and compute flight gate
    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    _, _, g_fl, _ = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)

    # Get flight state from contact sensor
    f, _, _ = _compute_contact_events(env, sensor_cfg)

    # Reward: flight gate * flight indicator, masked by jump_active
    reward = g_fl * f.to(g_fl.dtype)
    return reward * jump_active.to(reward.dtype)


def jump_flight_height_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    h_margin: float,
    sigma_h: float,
    gate_eps_u: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Flight height tracking reward: g_fl * exp(-((z - z_star) / sigma_h)^2).

    Args:
        env: The manager-based RL environment.
        command_name: Name of the command term (e.g., "waypoint_window").
        h_margin: Target height margin above reference path height (m).
        sigma_h: Standard deviation of exponential kernel (m).
        gate_eps_u: Smoothness parameter for flight phase gate.
        asset_cfg: Robot articulation configuration.

    Returns:
        Reward tensor of shape (num_envs,).
    """
    if sigma_h <= 0.0:
        raise ValueError(f"Expected sigma_h > 0.0, got {sigma_h}.")

    # Get jump phase parameters
    term, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    # Compute flight phase gate
    _, _, g_fl, _ = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)

    # Get current base height
    robot: Articulation = env.scene[asset_cfg.name]
    z = robot.data.root_pos_w[:, 2]

    # Compute target height
    z_ref = term.window_points_w[:, 0, 2]
    z_star = z_ref + h_margin

    reward = g_fl * torch.exp(-torch.square((z - z_star) / sigma_h))
    return reward * jump_active.to(reward.dtype)


def jump_flight_attitude_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    gate_eps_u: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Flight attitude penalty: g_fl * (roll^2 + pitch^2).

    This term penalizes excessive roll and pitch angles during the jump flight phase,
    encouraging the robot to maintain a level body posture for stable landing.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the command term (e.g., "waypoint_window").
        gate_eps_u: Smoothness parameter for flight phase gate.
        asset_cfg: Robot articulation configuration.

    Returns:
        Penalty tensor of shape (num_envs,).
    """
    # Get jump phase parameters
    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    # Compute flight phase gate
    _, _, g_fl, _ = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)

    # Get roll and pitch angles from base quaternion
    robot: Articulation = env.scene[asset_cfg.name]
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)

    # L2 penalty on roll and pitch
    theta_rp = torch.stack([roll, pitch], dim=1)
    penalty = torch.sum(torch.square(theta_rp), dim=1)

    reward = g_fl * penalty
    return reward * jump_active.to(reward.dtype)


def jump_flight_ang_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    gate_eps_u: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Flight angular velocity penalty: g_fl * (omega_x^2 + omega_y^2).

    This term penalizes excessive roll and pitch angular velocities during the jump
    flight phase, encouraging the robot to maintain a stable body orientation.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the command term (e.g., "waypoint_window").
        gate_eps_u: Smoothness parameter for flight phase gate.
        asset_cfg: Robot articulation configuration.

    Returns:
        Penalty tensor of shape (num_envs,).
    """
    # Get jump phase parameters
    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    # Compute flight phase gate
    _, _, g_fl, _ = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)

    # Get angular velocity around X and Y axes (roll rate, pitch rate)
    robot: Articulation = env.scene[asset_cfg.name]
    omega_xy = robot.data.root_ang_vel_w[:, :2]

    # L2 penalty on angular velocity
    penalty = torch.sum(torch.square(omega_xy), dim=1)

    reward = g_fl * penalty
    return reward * jump_active.to(reward.dtype)


def jump_landing_td_bonus(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    gate_eps_u: float = 0.03,
) -> torch.Tensor:
    """Landing touchdown bonus: g_post * TD.

    This reward encourages the robot to successfully make ground contact during the
    landing (post-jump) phase of a jump event.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the command term (e.g., "waypoint_window").
        sensor_cfg: Contact sensor configuration for detecting foot-ground contact.
        gate_eps_u: Smoothness parameter for landing phase gate.

    Returns:
        Reward tensor of shape (num_envs,).
    """
    # Get jump phase parameters
    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    # Compute landing (post-jump) phase gate
    _, _, _, g_post = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)
    # Detect touchdown event from contact sensor
    _, _, td = _compute_contact_events(env, sensor_cfg)

    reward = g_post * td.to(g_post.dtype)
    return reward * jump_active.to(reward.dtype)


def jump_landing_impact_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    gate_eps_u: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Landing impact penalty: g_post * TD * |v_z|.

    This term penalizes high vertical impact velocity at touchdown, encouraging
    the robot to achieve a soft and stable landing.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the command term (e.g., "waypoint_window").
        sensor_cfg: Contact sensor configuration for detecting foot-ground contact.
        gate_eps_u: Smoothness parameter for landing phase gate.
        asset_cfg: Robot articulation configuration.

    Returns:
        Penalty tensor of shape (num_envs,).
    """
    # Get jump phase parameters
    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    # Compute landing (post-jump) phase gate
    _, _, _, g_post = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)
    # Detect touchdown event from contact sensor
    _, _, td = _compute_contact_events(env, sensor_cfg)

    # Get vertical velocity magnitude
    robot: Articulation = env.scene[asset_cfg.name]
    v_z = torch.abs(robot.data.root_lin_vel_w[:, 2])

    reward = g_post * td.to(g_post.dtype) * v_z
    return reward * jump_active.to(reward.dtype)


def jump_landing_attitude_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    gate_eps_u: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Landing attitude penalty: g_post * (roll^2 + pitch^2).

    This term penalizes excessive roll and pitch angles at touchdown, encouraging
    the robot to maintain a level body posture for stable landing.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the command term (e.g., "waypoint_window").
        gate_eps_u: Smoothness parameter for landing phase gate.
        asset_cfg: Robot articulation configuration.

    Returns:
        Penalty tensor of shape (num_envs,).
    """
    # Get jump phase parameters
    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    # Compute landing (post-jump) phase gate
    _, _, _, g_post = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)

    # Get roll and pitch angles from base quaternion
    robot: Articulation = env.scene[asset_cfg.name]
    roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)

    # L2 penalty on roll and pitch
    theta_rp = torch.stack([roll, pitch], dim=1)
    penalty = torch.sum(torch.square(theta_rp), dim=1)

    reward = g_post * penalty
    return reward * jump_active.to(reward.dtype)


def jump_early_flight_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    gate_eps_u: float = 0.03,
) -> torch.Tensor:
    """Early flight penalty: g_pre * F.

    This penalty prevents the robot from taking off before the designated takeoff
    phase by penalizing any flight (zero contact) during the pre-jump phase.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the command term (e.g., "waypoint_window").
        sensor_cfg: Contact sensor configuration for detecting foot-ground contact.
        gate_eps_u: Smoothness parameter for pre-jump phase gate.

    Returns:
        Penalty tensor of shape (num_envs,).
    """
    # Get jump phase parameters
    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    # Compute pre-jump phase gate
    g_pre, _, _, _ = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)
    # Detect flight state from contact sensor
    f, _, _ = _compute_contact_events(env, sensor_cfg)

    reward = g_pre * f.to(g_pre.dtype)
    return reward * jump_active.to(reward.dtype)


def jump_noair_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    gate_eps_u: float = 0.03,
) -> torch.Tensor:
    """No-air penalty: g_fl * (1 - F).

    This penalty ensures the robot actually becomes airborne during the jump flight
    phase by penalizing any ground contact when the robot should be in flight.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the command term (e.g., "waypoint_window").
        sensor_cfg: Contact sensor configuration for detecting foot-ground contact.
        gate_eps_u: Smoothness parameter for flight phase gate.

    Returns:
        Penalty tensor of shape (num_envs,).
    """
    # Get jump phase parameters
    _, u_t, u_c, l_u, jump_active = _get_jump_phase_params(env, command_name)
    # Compute flight phase gate
    _, _, g_fl, _ = _compute_jump_phase_gates(u_t, u_c, l_u, gate_eps_u)
    # Detect flight state from contact sensor
    f, _, _ = _compute_contact_events(env, sensor_cfg)

    reward = g_fl * (~f).to(g_fl.dtype)
    return reward * jump_active.to(reward.dtype)
