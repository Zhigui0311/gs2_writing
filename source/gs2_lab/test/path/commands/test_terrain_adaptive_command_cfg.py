# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Launch Isaac Sim Simulator first."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

"""Rest everything follows."""

import pytest

from gs2_lab.tasks.manager_based.locomotion.path.mdp.commands.cfg import (
    WaypointWindowTerrainAdaptiveCommandCfg,
)


def test_terrain_adaptive_cfg_defaults():
    cfg = WaypointWindowTerrainAdaptiveCommandCfg()
    assert cfg.terrain_follow_smoothing_enabled is True
    assert cfg.terrain_follow_smoothing_passes == 2
    assert cfg.terrain_follow_kernel == (0.2, 0.6, 0.2)
    assert cfg.terrain_follow_max_dz_per_step_m == 0.06
    assert cfg.special_band_tolerance_m == 0.06


def test_kernel_validation_rejects_negative_value():
    with pytest.raises(ValueError):
        WaypointWindowTerrainAdaptiveCommandCfg(terrain_follow_kernel=(0.2, -0.1, 0.9))


def test_special_band_tolerance_m_must_be_non_negative():
    with pytest.raises(ValueError):
        WaypointWindowTerrainAdaptiveCommandCfg(special_band_tolerance_m=-0.01)
