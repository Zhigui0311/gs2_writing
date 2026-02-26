# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Launch Isaac Sim Simulator first."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

"""Rest everything follows."""

from types import SimpleNamespace

import torch

from gs2_lab.tasks.manager_based.locomotion.path.mdp.commands.terrain_adaptive import (
    _apply_single_gap_event,
    _smooth_and_limit,
)


def test_non_gap_profile_is_smoothed_and_limited():
    z_raw = torch.tensor([[0.0, 0.2, 0.0, 0.2, 0.0]], dtype=torch.float)
    z_smooth = _smooth_and_limit(z_raw, kernel=(0.2, 0.6, 0.2), passes=2, max_dz=0.06)
    assert torch.max(torch.abs(z_smooth[:, 1:] - z_smooth[:, :-1])) <= 0.06 + 1e-6


def test_single_gap_event_is_detected_and_active():
    terrain_hit_mask = torch.tensor([[True, True, False, False, True, True]])
    valid_vertices = torch.tensor([[True, True, True, True, True, True]])
    end_index = torch.tensor([5])
    path_arc_s = torch.tensor([[0.0, 0.2, 0.4, 0.7, 0.9, 1.2]], dtype=torch.float)
    path_end_time = torch.tensor([1.0], dtype=torch.float)

    cfg = SimpleNamespace(
        gap_min_width_m=0.0,
        gap_event_time_margin_s=0.25,
        gap_jump_amp_scale=1.0,
        gap_jump_amp_bias_m=0.05,
        gap_jump_amp_clamp_m=(0.08, 0.30),
        gap_jump_sigma_scale=1.0,
        gap_jump_sigma_clamp_s=(0.12, 0.5),
        path_dt=0.1,
    )

    _, _, _, event_active, _, valid_gap, _ = _apply_single_gap_event(
        terrain_hit_mask=terrain_hit_mask,
        valid_vertices=valid_vertices,
        end_index=end_index,
        path_arc_s=path_arc_s,
        path_end_time=path_end_time,
        cfg=cfg,
    )

    assert bool(event_active[0, 0])
    assert bool(valid_gap[0])
