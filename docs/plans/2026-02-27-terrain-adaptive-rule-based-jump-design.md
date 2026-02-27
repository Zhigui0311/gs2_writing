# Terrain-Adaptive Command Refactor Design (Rule-Based Gap/Ring Jump)

## 1. Background and Problem

The current jump-event generation in
`source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`
relies on projection/detection logic:

- Gap event is inferred from raycast miss patterns.
- Ring-platform event is inferred from terrain-height residual trends.

This has two issues:

1. The logic is complex and expensive.
2. Detection can produce false positives/negatives under sparse path sampling.

For this project, terrain structure is constrained:

- Each sub-terrain cell contains only one terrain type.
- Gap and ring platform do not coexist in the same sub-terrain.
- Terrain generator configuration is available at runtime from
  `self._env.scene.terrain.cfg.terrain_generator.sub_terrains`.

Therefore, jump-event generation can be changed from detection-based to rule-based.

## 2. Scope and Non-Goals

### 2.1 In Scope

- Remove existing gap/ring detection logic in `terrain_adaptive.py`.
- Generate gap/ring jump events directly from terrain-generator rules.
- For ring platform terrains, flatten path-z inside the ring band using rule-derived region
  (not residual detection).
- Keep tensor-parallel computation across environments.

### 2.2 Out of Scope

- No backward-compatibility fallback to old detection behavior.
- No autonomous training/play execution.
- No broad metric expansion beyond core tracking/progress use.

## 3. Agreed Design Decisions

1. Use **discrete terrain levels** mapped to **row-center difficulty**.
2. Identify special terrain by **sub-terrain config type** (not by names):
   - `MeshGapTerrainCfg`
   - `MeshFloatingRingTerrainCfg`
3. Keep existing adaptive mechanism for all non-special terrains.
4. Use **fixed geometric tolerance** around gap/ring bands to compensate path-vertex resolution.
5. Use solution direction equivalent to “Approach B”:
   - Rule-based event synthesis.
   - Rule-based ring flattening.

## 4. High-Level Architecture

### 4.1 Keep

- Terrain raycast query path (`terrain_z`, hit mask, fallback).
- Base adaptive z pipeline (`z_raw -> smooth/limit`) as default.
- Single-event interface (`event_amp`, `event_mu_t`, `event_sigma_t`, `event_active_mask`).

### 4.2 Remove

- Gap event detection from raycast-miss segment pattern.
- Ring event detection from residual/trend pattern.
- “Detected gap vs detected ring” arbitration logic.

### 4.3 Add

- Rule terrain-kind resolver from `terrain_types + sub_terrains`.
- Rule difficulty resolver from `terrain_levels`.
- Rule geometric band builder for gap/ring.
- Event synthesizer from band segment.
- Ring flattening from rule segment.

## 5. Runtime Data Flow

For each resample batch (`env_ids_tensor`):

1. Build default adaptive baseline:
   - Query terrain profile by raycast.
   - `z_raw = terrain_z + nominal_clearance`.
   - Apply smoothing/step-limit to get `z_base_follow`.

2. Resolve terrain kind for each environment:
   - Use `terrain.terrain_types[env_ids]` as sub-terrain type indices.
   - Map index to `sub_terrains` config list.
   - Build masks: `is_gap`, `is_ring`, `is_other`.

3. Resolve difficulty from level:
   - Use `terrain.terrain_levels[env_ids]`.
   - Convert to row-center normalized difficulty.
   - Map with generator `difficulty_range`.

4. Build rule geometric bands for special terrains:
   - Gap/ring band region over path vertices with fixed tolerance.

5. Synthesize event from first valid segment in the band:
   - Compute `start_idx`, `end_idx`, width, active mask.
   - Produce `amp`, `mu`, `sigma` using existing parameterized formulas.

6. Apply ring flattening:
   - Only for `is_ring` with valid segment.
   - Replace z in segment by endpoint linear interpolation.

7. Compose final outputs:
   - Final `z_base`: ring-flattened for ring envs; otherwise `z_base_follow`.
   - Final event: rule event for gap/ring envs; inactive for others.

## 6. Core Geometry and Formulae

### 6.1 Difficulty Mapping (Row Center)

Let:

- `L` = terrain level
- `R` = number of rows
- `difficulty_range = (d_min, d_max)`

Then:

```tex
d_norm = (L + 0.5) / R
difficulty = d_min + (d_max - d_min) * d_norm
```

### 6.2 Rule Parameters from Isaac Lab Terrain Functions

For `MeshGapTerrainCfg`:

```tex
gap_width = w_min + difficulty * (w_max - w_min)
```

For `MeshFloatingRingTerrainCfg`:

```tex
ring_width = w_min + difficulty * (w_max - w_min)
ring_height = h_max - difficulty * (h_max - h_min)
```

### 6.3 Band Region on Path Vertices

Use sub-terrain center as reference and define:

- `r = max(|dx|, |dy|)`
- `r_in = platform_width / 2`
- `r_out = r_in + width`
- fixed tolerance `tol`

Band test:

```tex
r in [r_in - tol, r_out + tol]
```

This tolerance is required to reduce miss due to finite path-vertex resolution,
especially when ring width is small.

## 7. Ring Flattening Rule

For valid ring segment `[start_idx, end_idx)`:

1. Read segment boundary z values from current terrain-follow baseline.
2. Build linear interpolation between boundaries over the segment.
3. Replace only segment vertices with interpolated values.

This keeps ring-region z smooth while avoiding residual-based ring detection.

## 8. Error Handling and Boundary Behavior

Hard failures (configuration/runtime contract violation):

- Missing `terrain_levels` or `terrain_types` in terrain importer.
- Missing/empty `terrain_generator.sub_terrains`.
- Out-of-range `terrain_types` index.

Soft behavior (valid runtime edge cases):

- No valid band segment on current path: event inactive for that env.
- Invalid/degenerate segment (`end_idx <= start_idx`): event inactive.
- Non-special terrain types: keep adaptive z and no special event.

## 9. Configuration Changes

In `commands/cfg.py` (`WaypointWindowTerrainAdaptiveCommandCfg`):

- Add fixed tolerance for special band matching:
  - `special_band_tolerance_m` (new)
- Keep gap/ring jump amplitude/sigma parameterization fields.
- Remove ring/gap detection-threshold fields that become obsolete.
- Update `__post_init__` validation accordingly.

## 10. Metrics Policy

Do not introduce many new diagnostic metrics for this refactor.
Keep metrics focused on tracking quality and average progress delta.

## 11. File-Level Change Plan

### 11.1 `terrain_adaptive.py`

- Delete old helper functions for gap/ring detection.
- Add helper functions for:
  - terrain-kind resolution by config type,
  - level-to-difficulty mapping,
  - rule band building with fixed tolerance,
  - event synthesis from rule segment,
  - ring flattening from rule segment.
- Refactor `_compute_z_profile_for_resample` to use new pipeline.
- Keep tensor-parallel operations (no Python loop over env dimension).

### 11.2 `cfg.py`

- Add new fixed tolerance config field.
- Remove obsolete detection-specific config fields and validations.

### 11.3 Tests

Update/create tests in `source/gs2_lab/test/path/commands/`:

- level-to-difficulty row-center mapping.
- type-based terrain-kind classification.
- band index extraction with fixed tolerance.
- ring flattening correctness (inside segment changed, outside unchanged).
- non-special terrain keeps adaptive baseline behavior.

## 12. Risks and Mitigations

1. Rule-model mismatch to actual generated mesh in curriculum randomness.
   - Mitigation: row-center mapping with tolerance; keep non-special adaptive baseline.

2. Small-width ring may still miss if tolerance is too small.
   - Mitigation: expose `special_band_tolerance_m` for tuning.

3. Over-flattening may reduce useful vertical cue.
   - Mitigation: flatten only inside valid ring band and keep surrounding baseline untouched.

## 13. Manual Verification Commands (for user)

Use repository runtime policy (`GS2_PYTHON_CMD` + timeout):

```bash
source .ai/gs2_runtime.env
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/list_envs.py
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/zero_agent.py --task <TASK_ID> --num_envs 8
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/random_agent.py --task <TASK_ID> --num_envs 8
```

Note: `scripts/rsl_rl/train.py` and `scripts/rsl_rl/play.py` are intentionally not run autonomously.
