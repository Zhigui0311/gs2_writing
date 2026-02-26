# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Launch Isaac Sim Simulator first."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

"""Rest everything follows."""

from gs2_lab.tasks.manager_based.locomotion.path import mdp


def test_terrain_adaptive_command_is_exported():
    assert hasattr(mdp, "WaypointWindowTerrainAdaptiveCommand")
