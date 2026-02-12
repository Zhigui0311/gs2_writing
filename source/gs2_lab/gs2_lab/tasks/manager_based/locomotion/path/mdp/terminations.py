# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination helpers specific to path-command locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def path_tracking_limit(
    env: ManagerBasedRLEnv,
    command_name: str,
    max_xy_error: float = 0.30,
    max_z_error: float = 0.20,
) -> torch.Tensor:
    """Terminate episodes when tracking errors exceed limits.

    These thresholds are intentionally looser than the reward corridors (0.15 m for xy, 0.05 m for z).
    Early termination improves sample efficiency and avoids wasting rollout steps in unrecoverable states.
    
    Please take care when setting max_z_error, with consideration of the robot's default root height and the 
    path base height sampling range. If max_z_error is too tight, it may cause false positives at reset 
    when the robot is initialized with a large initial height error.
    """
    term = env.command_manager.get_term(command_name)

    cross_track_bad = term.cross_track_error_xy > max_xy_error
    height_bad = term.height_error.abs() > max_z_error
    return torch.logical_or(cross_track_bad, height_bad)

