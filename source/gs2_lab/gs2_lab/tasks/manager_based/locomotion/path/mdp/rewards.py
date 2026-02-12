# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions specific to path-command locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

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


def align_start_tangent_with_base_vel_xy(
    env: ManagerBasedRLEnv,
    command_name: str,
    num_fit_points: int = 4,
    min_speed: float = 0.10,
) -> torch.Tensor:
    """Reward alignment between start-segment path tangent and base velocity direction in world XY."""
    if num_fit_points < 2:
        raise ValueError(f"Expected num_fit_points >= 2, got {num_fit_points}.")
    if min_speed <= 0.0:
        raise ValueError(f"Expected min_speed > 0.0, got {min_speed}.")

    term = _get_path_term(env, command_name)
    num_waypoints = term.window_points_w.shape[1]
    if num_fit_points > num_waypoints:
        raise ValueError(
            f"Expected num_fit_points <= available waypoints ({num_waypoints}), got {num_fit_points}."
        )

    points_xy = term.window_points_w[:, :num_fit_points, :2]
    tangent_xy = points_xy[:, -1, :] - points_xy[:, 0, :]
    tangent_norm = torch.linalg.norm(tangent_xy, dim=1)

    asset = env.scene["robot"]
    vel_xy = asset.data.root_lin_vel_w[:, :2]
    speed = torch.linalg.norm(vel_xy, dim=1)

    eps = 1.0e-6
    tangent_hat = tangent_xy / tangent_norm.unsqueeze(1).clamp_min(eps)
    vel_hat = vel_xy / speed.unsqueeze(1).clamp_min(eps)

    cosine = torch.sum(tangent_hat * vel_hat, dim=1)
    reward = torch.clamp(cosine, min=0.0, max=1.0)

    valid_tangent = tangent_norm > eps
    valid_speed = speed >= min_speed
    valid_mask = torch.logical_and(valid_tangent, valid_speed)
    return reward * valid_mask.to(reward.dtype)


def path_bump_air_time_bonus(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.35,
) -> torch.Tensor:
    """Reward air-time only when the command currently traverses a positive bump event.

    This term is intended for jump variants. For flat walking it should remain disabled (weight=0).
    """
    term = _get_path_term(env, command_name)
    if not hasattr(term, "bump_active"):
        return torch.zeros(env.num_envs, device=env.device)

    # Activate only around the currently commanded bump segment.
    command_u = term.s_curr / torch.clamp(term.path_len, min=1.0e-6)
    centers = term.z_profile_params[:, 1]
    lengths = term.z_profile_params[:, 2]
    amplitudes = term.z_profile_params[:, 0]

    in_event = torch.abs(command_u - centers) <= 0.5 * lengths
    positive_event = amplitudes > 0.0
    active_mask = torch.logical_and(term.bump_active, torch.logical_and(in_event, positive_event))

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]

    reward = torch.sum(torch.clamp(last_air_time - threshold, min=0.0) * first_contact, dim=1)
    return reward * active_mask.to(reward.dtype)
