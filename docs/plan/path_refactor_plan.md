# Path Refactor Plan (Walk-First, v2.1)

## 1. Scope and Priority

This plan covers:

- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path`

Constraints:

- Keep the existing file/folder layout.
- Fully replace internal training mechanisms where needed.
- **Prioritize a minimal working walk implementation first**.
- Defer jump implementation.
- Do not modify symmetry implementation in this phase.

References:

- `docs/design/waypoints_command_spec.md`
- `docs/isaaclab_dev/terrain_in_isaaclab.md`
- `docs/isaaclab_dev/some_tips.md`

## 2. Hard Decisions for This Iteration

1. `mdp/commands.py` is rewritten almost from scratch.
2. Command class names are renamed to match spec terminology.
3. `mdp/rewards.py` removes all legacy rewards; keep only a small placeholder set.
4. `mdp/terminations.py` is aligned to the new playback mechanism.
5. `walk_env_cfg.py` is updated accordingly.
6. `jump_env_cfg.py` is reduced to placeholder/TODO only for now.
7. `rsl_rl_ppo_cfg.py` stays mostly unchanged.
8. `mdp/symmetry` is not changed now, but explicitly tracked as a follow-up topic.

## 3. Naming Alignment (Old -> New)

### 3.1 Command Class Names

- `WindowedPathCommand` -> `WaypointWindowCommand`
- `WindowedPathCommandCfg` -> `WaypointWindowCommandCfg`

### 3.2 Core Internal Names

- `path_time_ref`
- `path_dt`
- `waypoint_dt`
- `speed_scale`
- `resample_period`
- `waypoint_window`
- `e_xy`
- `e_z`

## 4. File-by-File Refactor Plan

### 4.1 `path/mdp/commands.py` (major rewrite)

Target implementation:

1. Resample full `path` (XY vertices + time-domain Z profile).
2. Step update: advance `path_time_ref` with clamping.
3. Sample future `waypoint_window` by `waypoint_dt`.
4. Transform world waypoints into yaw-only `command_frame`.
5. Output flattened command tensor `(num_envs, num_waypoints * 3)`.
6. Maintain diagnostics `e_xy` and `e_z`.

Constraints:

- No Python loop over env dimension.
- Keep finite/shape guards.

### 4.2 `path/mdp/rewards.py` (minimal placeholders)

This phase removes all legacy rewards and keeps only a small placeholder set:

- `waypoint_tracking_xy_exp` (from `e_xy`)
- `waypoint_tracking_z_exp` (from `e_z`)
- `path_progress_reward` (from new playback progress)

Reward design tuning is intentionally deferred.

### 4.3 `path/mdp/terminations.py`

Align to new mechanism:

- `path_tracking_limit` based on `e_xy/e_z`
- `time_out` (existing framework behavior)
- optional `invalid_command` for non-finite command output

### 4.4 `path/config/go2/walk_env_cfg.py`

Update to the new command/reward surface:

- use renamed command cfg class and fields
- wire only placeholder rewards
- keep curriculum minimal and decoupled from removed fields
- ensure walk/play/debug variants instantiate

### 4.5 `path/config/go2/jump_env_cfg.py`

Current-phase action:

- remove current jump mechanism content
- keep placeholder skeleton (TODO)
- not a validation target in this phase

Related registration impact:

- temporarily disable jump task registrations in `path/config/go2/__init__.py` to avoid partial-config failures.

### 4.6 `path/config/go2/agents/rsl_rl_ppo_cfg.py`

Keep mostly unchanged; only update references if rename propagation requires it.

### 4.7 `path/mdp/symmetry/*`

No changes in this phase.

Follow-up note:

- after command semantics stabilization, verify symmetry state/action mappings are still valid.

## 5. Phased Execution (Walk-First)

### Phase A: Rename and teardown

- apply command class rename
- remove old Bezier/projection core logic

Exit criteria:

- imports and task instantiation pass after rename migration.

### Phase B: Minimal command pipeline

- implement full time-playback command pipeline
- expose `e_xy/e_z`

Exit criteria:

- command shape is correct and finite in smoke runs.

### Phase C: Minimal rewards/terminations + walk cfg

- add placeholder rewards
- switch terminations to new diagnostics
- update walk cfg wiring

Exit criteria:

- walk task passes zero/random smoke runs.

### Phase D: Walk-only sanity training

- run short training sanity check
- collect reward-design issues for next iteration

Exit criteria:

- no immediate training collapse; basic learning signal exists.

### Phase E: Deferred work

- jump mechanism rebuild
- symmetry adaptation and test re-enable

## 6. Risks and Mitigations

Risks:

1. Rename propagation misses references.
2. Time clipping/interpolation boundary bugs in command playback.
3. Placeholder rewards provide weak/conflicting signals.
4. Jump registrations left enabled while jump cfg is placeholder-only.

Mitigations:

- migrate references in `path_env_cfg.py`, `walk_env_cfg.py`, `config/go2/__init__.py` together.
- keep command assertions and runtime diagnostics.
- execute walk-only validation before restoring jump/symmetry tracks.

## 7. Manual Validation Commands (Walk Only)

1. `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/list_envs.py --keyword Gs2-Path-Walk`
2. `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/zero_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8`
3. `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8`
4. User-run short training: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/rsl_rl/train.py --task Gs2-Path-Walk-Unitree-Go2-v0`

