# Terrain-Adaptive Rule-Based Jump Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace detection-based gap/ring jump logic in terrain-adaptive command with rule-based generation from sub-terrain config types and terrain levels, while keeping adaptive behavior for non-gap/non-ring terrains.

**Architecture:** Keep the existing terrain query and adaptive z-follow baseline, then branch only for special terrain types (`MeshGapTerrainCfg`, `MeshFloatingRingTerrainCfg`) using rule-derived geometric bands with fixed tolerance. Generate single-slot jump events from rule segments and apply ring-only z flattening via interpolation over the detected rule band segment. Remove old detection helpers and obsolete cfg fields/validations.

**Tech Stack:** Python 3.11, PyTorch tensor ops, Isaac Lab manager-based command framework, pytest, ruff.

---

### Task 1: Add failing tests for rule helpers (difficulty, type mapping, band tolerance)

**Files:**
- Modify: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py`
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`

**Step 1: Write the failing tests**

Add tests for:
- row-center difficulty mapping from `terrain_levels`
- type-based terrain-kind masks
- fixed tolerance band inclusion behavior

```python
def test_map_levels_to_difficulty_row_center():
    levels = torch.tensor([0, 4, 9], dtype=torch.long)
    difficulty = _map_levels_to_difficulty_row_center(
        levels=levels, num_rows=10, difficulty_range=(0.0, 1.0)
    )
    assert torch.allclose(difficulty, torch.tensor([0.05, 0.45, 0.95]))
```

```python
def test_rule_band_with_tolerance_captures_near_boundary_vertices():
    r = torch.tensor([[0.49, 0.51, 0.62]])
    mask = _band_mask_from_square_radius(r, r_in=0.5, r_out=0.6, tol=0.03)
    assert torch.equal(mask, torch.tensor([[True, True, True]]))
```

**Step 2: Run tests to verify they fail**

Run:

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py -k "difficulty or tolerance or terrain_kind" -v
```

Expected: FAIL because helper functions do not exist yet.

**Step 3: Commit failing test scaffold**

```bash
git add source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py
git commit -m "test: add failing tests for rule-based terrain helpers"
```

### Task 2: Implement minimal rule helper functions to satisfy tests

**Files:**
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`
- Test: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py`

**Step 1: Write minimal implementation**

Add helper functions:
- `_map_levels_to_difficulty_row_center(...)`
- `_resolve_special_terrain_kind_masks(...)`
- `_band_mask_from_square_radius(...)`

```python
def _map_levels_to_difficulty_row_center(levels, num_rows, difficulty_range):
    d_min, d_max = difficulty_range
    d_norm = (levels.to(torch.float) + 0.5) / float(num_rows)
    return d_min + (d_max - d_min) * d_norm
```

```python
def _band_mask_from_square_radius(r, r_in, r_out, tol):
    return (r >= (r_in - tol)) & (r <= (r_out + tol))
```

**Step 2: Run focused tests**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py -k "difficulty or tolerance or terrain_kind" -v
```

Expected: PASS for new helper tests.

**Step 3: Commit**

```bash
git add source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py
git commit -m "feat: add rule helper primitives for terrain-adaptive command"
```

### Task 3: Add failing tests for rule-based event extraction and ring flattening

**Files:**
- Modify: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py`
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`

**Step 1: Write the failing tests**

Add tests for:
- extracting first contiguous rule segment to `start_idx/end_idx`
- event active toggling for degenerate segments
- ring flattening only inside `[start_idx, end_idx)`

```python
def test_ring_flatten_only_changes_segment():
    z = torch.tensor([[0.2, 0.4, 0.6, 0.4, 0.2]], dtype=torch.float)
    start = torch.tensor([1], dtype=torch.long)
    end = torch.tensor([4], dtype=torch.long)
    use = torch.tensor([True])
    z_out = _apply_segment_linear_flatten(z, start, end, use)
    assert torch.allclose(z_out[:, :1], z[:, :1])
    assert torch.allclose(z_out[:, 4:], z[:, 4:])
```

**Step 2: Run tests to verify failures**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py -k "segment or flatten or event" -v
```

Expected: FAIL because these helpers are not implemented.

**Step 3: Commit failing tests**

```bash
git add source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py
git commit -m "test: add failing tests for rule segment and ring flatten logic"
```

### Task 4: Implement rule segment extraction, event synthesis, and ring flatten helper

**Files:**
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`
- Test: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py`

**Step 1: Implement minimal code**

Add helper functions:
- `_first_segment_indices_from_mask(...)`
- `_synthesize_single_event_from_segment(...)`
- `_apply_segment_linear_flatten(...)`

Reuse existing gap/ring event parameterization (`amp/mu/sigma` clamp behavior), but input is now rule segment instead of detection output.

**Step 2: Run focused tests**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py -k "segment or flatten or event" -v
```

Expected: PASS.

**Step 3: Commit**

```bash
git add source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py
git commit -m "feat: add rule segment event and ring flatten helpers"
```

### Task 5: Refactor command runtime to use rule-based special-terrain flow

**Files:**
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`

**Step 1: Replace old detection pipeline in `_compute_z_profile_for_resample`**

Implement sequence:
- build `z_base_follow` (existing smooth/limit behavior)
- resolve `is_gap/is_ring/is_other` from terrain type index and sub-terrain cfg type
- map level to difficulty using row-center formula
- compute rule width params (`gap_width`, `ring_width`, `ring_height`)
- construct band mask with fixed tolerance
- synthesize event for gap/ring only
- apply ring flatten in ring segment only
- keep non-special terrain on baseline adaptive z

**Step 2: Delete obsolete detection helpers and dead code**

Remove:
- gap-miss segment detector helper
- ring-residual detector helper
- detector-specific metric accumulation logic

**Step 3: Run command tests**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py source/gs2_lab/test/path/commands/test_terrain_adaptive_command_import.py -v
```

Expected: PASS.

**Step 4: Commit**

```bash
git add source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py source/gs2_lab/test/path/commands/test_terrain_adaptive_command_import.py
git commit -m "refactor: switch terrain-adaptive jump logic to rule-based special terrains"
```

### Task 6: Update command config fields and validation (remove obsolete detection params)

**Files:**
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/cfg.py`
- Modify: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py`
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/leap_env_cfg.py`

**Step 1: Write failing cfg tests**

Add/adjust tests for:
- new `special_band_tolerance_m` validation
- removed obsolete detect fields

```python
def test_special_band_tolerance_m_must_be_non_negative():
    cfg = WaypointWindowTerrainAdaptiveCommandCfg(...)
    cfg.special_band_tolerance_m = -0.01
    with pytest.raises(ValueError):
        cfg.__post_init__()
```

**Step 2: Run failing cfg tests**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py -v
```

Expected: FAIL.

**Step 3: Implement cfg updates**

- Add `special_band_tolerance_m`.
- Remove obsolete ring detection threshold fields.
- Update `__post_init__` validation.
- Update `leap_env_cfg.py` command cfg construction accordingly.

**Step 4: Re-run cfg tests**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py -v
```

Expected: PASS.

**Step 5: Commit**

```bash
git add source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/cfg.py source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/leap_env_cfg.py
git commit -m "refactor: simplify terrain-adaptive cfg for rule-based special bands"
```

### Task 7: Run full targeted validation and lint

**Files:**
- Modify: none expected (unless fixes required)

**Step 1: Run path command test subset**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands -v
```

Expected: PASS.

**Step 2: Run format/lint**

```bash
ruff check --fix source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands source/gs2_lab/test/path/commands
ruff format source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands source/gs2_lab/test/path/commands
```

Expected: no remaining violations in touched files.

**Step 3: Re-run key tests after lint/format**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py -v
```

Expected: PASS.

**Step 4: Commit**

```bash
git add -A
git commit -m "test: finalize rule-based terrain-adaptive command validation"
```

### Task 8: Manual runtime smoke commands for user verification

**Files:**
- Modify: none

**Step 1: Verify environment registry**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/list_envs.py --keyword Gs2-Path
```

Expected: target path tasks listed.

**Step 2: Zero-action smoke test**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/zero_agent.py --task <TASK_ID> --num_envs 8
```

Expected: no crash/NaN.

**Step 3: Random-action smoke test**

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/random_agent.py --task <TASK_ID> --num_envs 8
```

Expected: stable stepping without runtime errors.

## Implementation Notes

- Use @test-driven-development for each logic chunk before implementation.
- If any regression appears, use @systematic-debugging before patching.
- Before claiming completion, enforce @verification-before-completion (commands + observed results).
- Keep each commit atomic and scoped to one concern.

