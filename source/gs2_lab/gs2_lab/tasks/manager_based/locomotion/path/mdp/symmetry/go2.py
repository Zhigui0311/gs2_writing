# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Functions to specify the left-right symmetry in the observation and action space for Go2 path tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states"]


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Augments the given observations and actions by applying left-right symmetry transformations.

    This function creates augmented versions of the provided observations and actions by applying
    two transformations: original and left-right mirrored.

    Args:
        env: The environment instance.
        obs: The original observation tensor dictionary. Defaults to None.
        actions: The original actions tensor. Defaults to None.

    Returns:
        Augmented observations and actions tensors, or None if the respective input was None.
    """
    del env  # Not needed for this task's observation layout.

    # observations
    if obs is not None:
        batch_size = obs.batch_size[0]
        # since we have 2 different symmetries, we need to augment the batch size by 2
        obs_aug = obs.repeat(2)

        # policy observation group
        # -- original
        if "policy" in obs.keys():
            obs_aug["policy"][:batch_size] = obs["policy"][:]
            # -- left-right
            obs_aug["policy"][batch_size : 2 * batch_size] = _transform_policy_obs_left_right(obs["policy"])

        # critic observation group (optional)
        # -- original
        if "critic" in obs.keys():
            obs_aug["critic"][:batch_size] = obs["critic"][:]
            # -- left-right
            obs_aug["critic"][batch_size : 2 * batch_size] = _transform_critic_obs_left_right(obs["critic"])
    else:
        obs_aug = None

    # actions
    if actions is not None:
        batch_size = actions.shape[0]
        # since we have 2 different symmetries, we need to augment the batch size by 2
        actions_aug = torch.zeros(batch_size * 2, actions.shape[1], device=actions.device, dtype=actions.dtype)
        # -- original
        actions_aug[:batch_size] = actions
        # -- left-right
        actions_aug[batch_size : 2 * batch_size] = _transform_actions_left_right(actions)
    else:
        actions_aug = None

    return obs_aug, actions_aug


"""
Symmetry functions for observations.
"""


def _transform_policy_obs_left_right(obs: torch.Tensor) -> torch.Tensor:
    """Apply a left-right symmetry transformation to the policy observation tensor."""
    return _transform_obs_group_left_right(obs)


def _transform_critic_obs_left_right(obs: torch.Tensor) -> torch.Tensor:
    """Apply a left-right symmetry transformation to the critic observation tensor."""
    return _transform_obs_group_left_right(obs)


def _transform_obs_group_left_right(obs: torch.Tensor) -> torch.Tensor:
    """Apply a left-right symmetry transformation to an observation group.

    Expected layout:
    [base_lin_vel(3), base_ang_vel(3), projected_gravity(3), path_commands(3 * W),
     joint_pos(12), joint_vel(12), actions(12)].
    """
    obs_dim = obs.shape[-1]
    fixed_dim = 9 + 12 + 12 + 12
    path_dim = obs_dim - fixed_dim
    if path_dim <= 0 or path_dim % 3 != 0:
        raise ValueError(
            f"Expected observation layout [9 + 3*W + 36], got obs_dim={obs_dim} with inferred path_dim={path_dim}."
        )

    mirrored = obs.clone()
    device = mirrored.device

    s_lin = slice(0, 3)
    s_ang = slice(3, 6)
    s_grav = slice(6, 9)
    s_path = slice(9, 9 + path_dim)
    s_jpos = slice(s_path.stop, s_path.stop + 12)
    s_jvel = slice(s_jpos.stop, s_jpos.stop + 12)
    s_act = slice(s_jvel.stop, s_jvel.stop + 12)

    mirrored[:, s_lin] *= torch.tensor([1.0, -1.0, 1.0], device=device)
    mirrored[:, s_ang] *= torch.tensor([-1.0, 1.0, -1.0], device=device)
    mirrored[:, s_grav] *= torch.tensor([1.0, -1.0, 1.0], device=device)

    path = mirrored[:, s_path].view(mirrored.shape[0], -1, 3)
    path[..., 1] *= -1.0
    mirrored[:, s_path] = path.view(mirrored.shape[0], path_dim)

    mirrored[:, s_jpos] = _switch_go2_joints_left_right(mirrored[:, s_jpos])
    mirrored[:, s_jvel] = _switch_go2_joints_left_right(mirrored[:, s_jvel])
    mirrored[:, s_act] = _switch_go2_joints_left_right(mirrored[:, s_act])
    return mirrored


"""
Symmetry functions for actions.
"""


def _transform_actions_left_right(actions: torch.Tensor) -> torch.Tensor:
    """Applies a left-right symmetry transformation to the actions tensor."""
    mirrored = actions.clone()
    mirrored[:] = _switch_go2_joints_left_right(mirrored)
    return mirrored


"""
Helper functions for symmetry.

For Go2 in Isaac Lab, the joint ordering is as follows:
[
    'FL_hip_joint',   'FR_hip_joint',   'RL_hip_joint',   'RR_hip_joint',
    'FL_thigh_joint', 'FR_thigh_joint', 'RL_thigh_joint', 'RR_thigh_joint',
    'FL_calf_joint',  'FR_calf_joint',  'RL_calf_joint',  'RR_calf_joint'
]

Correspondingly:

* FL = left front --> [0, 4, 8]
* RL = left rear  --> [2, 6, 10]
* FR = right front --> [1, 5, 9]
* RR = right rear  --> [3, 7, 11]
"""


def _switch_go2_joints_left_right(joint_data: torch.Tensor) -> torch.Tensor:
    """Applies a left-right symmetry transformation to the joint data tensor."""
    if joint_data.shape[-1] != 12:
        raise ValueError(f"Expected last dimension to be 12 for Go2 joints, got {joint_data.shape[-1]}.")

    switched = torch.zeros_like(joint_data)

    left_leg_indices = [0, 4, 8, 2, 6, 10]
    right_leg_indices = [1, 5, 9, 3, 7, 11]

    # left <-- right
    switched[..., left_leg_indices] = joint_data[..., right_leg_indices]
    # right <-- left
    switched[..., right_leg_indices] = joint_data[..., left_leg_indices]
    # flip sign of hip joints
    switched[..., [0, 1, 2, 3]] *= -1.0

    return switched
