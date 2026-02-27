# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to create curriculum for the learning environment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_levels_path_progress(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str,
    progress_up_thresh: float,
    progress_down_thresh: float,
) -> torch.Tensor:
    """Curriculum based on normalized path progress over an episode.

    Uses the per-episode accumulated path progress from the command term metrics and compares it
    against the total path arc length to decide whether to move to harder or easier terrains.
    """
    if progress_up_thresh < 0.0 or progress_up_thresh > 1.0:
        raise ValueError(f"Expected progress_up_thresh in [0, 1], got {progress_up_thresh}.")
    if progress_down_thresh < 0.0 or progress_down_thresh > 1.0:
        raise ValueError(f"Expected progress_down_thresh in [0, 1], got {progress_down_thresh}.")

    command = env.command_manager.get_term(command_name)
    terrain: TerrainImporter = env.scene.terrain

    env_ids_tensor = torch.as_tensor(env_ids, device=env.device)
    if env_ids_tensor.numel() == 0:
        return torch.mean(terrain.terrain_levels.float())

    progress_sum = command.metrics["progress_delta"][env_ids_tensor]
    path_total_s = command.path_total_s_xy[env_ids_tensor]

    eps = 1.0e-6
    denom = torch.clamp_min(path_total_s, eps)
    progress_ratio = torch.clamp(progress_sum / denom, min=0.0, max=1.0)

    move_up = progress_ratio >= progress_up_thresh
    move_down = progress_ratio <= progress_down_thresh
    move_down &= ~move_up

    terrain.update_env_origins(env_ids_tensor, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())
