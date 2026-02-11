# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions for path-command locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import WindowedPathCommand


def _get_path_term(env: "ManagerBasedRLEnv", command_name: str) -> "WindowedPathCommand":
    return env.command_manager.get_term(command_name)


def track_path_progress(
    env: "ManagerBasedRLEnv", command_name: str, clamp_max: float = 0.20, clamp_min: float = 0.0
) -> torch.Tensor:
    """Reward positive progress along the generated path."""
    term = _get_path_term(env, command_name)
    return torch.clamp(term.progress_delta, min=clamp_min, max=clamp_max)


def track_cross_track_xy_exp(env: "ManagerBasedRLEnv", std: float, command_name: str) -> torch.Tensor:
    """Reward staying close to the path centerline in the XY plane."""
    term = _get_path_term(env, command_name)
    return torch.exp(-torch.square(term.cross_track_error_xy) / (std**2))


def track_base_height_to_path_z_exp(env: "ManagerBasedRLEnv", std: float, command_name: str) -> torch.Tensor:
    """Reward tracking the path's vertical profile."""
    term = _get_path_term(env, command_name)
    return torch.exp(-torch.square(term.height_error) / (std**2))


def path_bump_air_time_bonus(
    env: "ManagerBasedRLEnv",
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.35,
) -> torch.Tensor:
    """Reward air-time only when the command currently traverses a positive bump event."""
    term = _get_path_term(env, command_name)
    if not hasattr(term, "bump_active"):
        return torch.zeros(env.num_envs, device=env.device)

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
