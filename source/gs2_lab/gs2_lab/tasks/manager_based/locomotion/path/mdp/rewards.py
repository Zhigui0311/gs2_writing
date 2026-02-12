# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions specific to path-command locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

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


def path_error_corridor_soft_wall_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    error_key: Literal["xy", "z_abs"],
    threshold: float,
    soft_wall_scale: float = 20.0,
) -> torch.Tensor:
    """Penalty for path-tracking errors with a corridor and a soft wall.

    This function returns a positive penalty (shape: (num_envs,)).
    Configure it with a negative reward weight in the environment config.

    The shaping has two parts:
    - Mild continuous penalty inside the corridor: (e / threshold)^2
    - Stronger penalty outside the corridor (soft wall): soft_wall_scale * (max(0, e - threshold) / threshold)^2
    """
    if threshold <= 0.0:
        raise ValueError(f"Expected threshold > 0.0, got {threshold}.")
    if soft_wall_scale < 0.0:
        raise ValueError(f"Expected soft_wall_scale >= 0.0, got {soft_wall_scale}.")

    term = _get_path_term(env, command_name)

    if error_key == "xy":
        # Cross-track error in meters (shape: (num_envs,)).
        error = term.cross_track_error_xy
    elif error_key == "z_abs":
        # Absolute height tracking error in meters (shape: (num_envs,)).
        error = term.height_error.abs()
    else:
        raise ValueError(f"Unknown error_key '{error_key}'. Expected 'xy' or 'z_abs'.")

    # Normalize by the corridor threshold to make the shaping easier to tune across tasks.
    error_in = error / threshold
    excess = torch.clamp(error - threshold, min=0.0) / threshold

    return torch.square(error_in) + soft_wall_scale * torch.square(excess)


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

