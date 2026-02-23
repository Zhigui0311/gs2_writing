# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions for path-command locomotion (walk-first minimal set)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import WaypointWindowCommand


def _get_path_term(env: ManagerBasedRLEnv, command_name: str) -> WaypointWindowCommand:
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
    error = term.e_xy
    return torch.exp(-torch.square(error / std))


def track_path_z_abs_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Reward absolute Z-height tracking accuracy with an exponential kernel."""
    if std <= 0.0:
        raise ValueError(f"Expected std > 0.0, got {std}.")

    term = _get_path_term(env, command_name)
    error = term.e_z.abs()
    return torch.exp(-torch.square(error / std))


def path_feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    ref_speed_min: float = 0.1,
) -> torch.Tensor:
    """Reward foot air-time at touchdown when path reference speed is active.

    Compared with the velocity-task `feet_air_time`, this version uses path semantics
    for motion gating instead of velocity-command magnitude.
    """
    if threshold < 0.0:
        raise ValueError(f"Expected threshold >= 0.0, got {threshold}.")
    if ref_speed_min < 0.0:
        raise ValueError(f"Expected ref_speed_min >= 0.0, got {ref_speed_min}.")

    term = _get_path_term(env, command_name)

    if term.window_points_w.shape[1] >= 2:
        waypoint_dt = float(term.cfg.waypoint_dt)
        if waypoint_dt <= 0.0:
            raise ValueError(f"Expected waypoint_dt > 0.0, got {waypoint_dt}.")
        ref_speed = (
            torch.linalg.norm(term.window_points_w[:, 1, :2] - term.window_points_w[:, 0, :2], dim=1) / waypoint_dt
        )
    else:
        # Fallback for degenerate one-waypoint configs.
        ref_speed = torch.clamp_min(term.progress_delta / env.step_dt, 0.0)

    active_mask = ref_speed > ref_speed_min

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    return reward * active_mask.to(reward.dtype)
