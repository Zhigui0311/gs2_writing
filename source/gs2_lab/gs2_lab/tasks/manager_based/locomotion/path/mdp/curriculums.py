# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum helpers for path-command locomotion.

The initial flat-terrain path tracking environment keeps curriculum minimal.
This module provides placeholders for future command-shape progression.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def tighten_corridors_over_time(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Placeholder: gradually tighten tracking corridors during training.

    This can be implemented by updating reward parameters (thresholds / soft-wall scales)
    based on training steps or success metrics.
    """
    # TODO: Implement when corridor scheduling is introduced.
    return torch.zeros(env.num_envs, device=env.device)


def increase_path_curvature_difficulty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Placeholder: increase path curvature / complexity over time.

    This can be implemented by adjusting command sampling parameters in `WindowedPathCommandCfg`.
    """
    # TODO: Implement when shape curriculum is introduced.
    return torch.zeros(env.num_envs, device=env.device)

