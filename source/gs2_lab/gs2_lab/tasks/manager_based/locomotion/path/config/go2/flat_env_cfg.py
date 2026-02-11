# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from .walk_env_cfg import UnitreeGo2PathWalkEnvCfg, UnitreeGo2PathWalkEnvCfg_PLAY


@configclass
class UnitreeGo2PathFlatEnvCfg(UnitreeGo2PathWalkEnvCfg):
    """Backward compatible alias for walking path-command environment."""

    pass


class UnitreeGo2PathFlatEnvCfg_PLAY(UnitreeGo2PathWalkEnvCfg_PLAY):
    """Backward compatible play alias for walking path-command environment."""

    pass
