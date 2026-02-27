# Path Terrain Adaptive Mixed Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 在 Path 任务中新增 Terrain-Adaptive Mixed command 与 Go2 混合地形环境配置，使同一 command 在 gap、台阶、高台与斜坡地形下都能稳定生成可学习路径命令。  

**Architecture:** 复用 `WaypointWindowBaseCommand` 的 XY 采样与播放主流程，在新 command 中接入基于 terrain raycast 的 `z_raw=terrain_z+clearance`，再做时序平滑和 `dz` 限幅，并在 raycast miss 处叠加单 gap 事件。环境侧新增独立 `terrain_adaptive_env_cfg.py`，不改现有 GapJump 行为，通过新 Gym IDs 完成接线与 smoke 验证。  

**Tech Stack:** Python 3.11、Isaac Lab Manager-Based RL、PyTorch 张量并行、Ruff、Pytest（新增轻量单测）

---

## 执行约束

- 参考技能：`@test-driven-development`、`@verification-before-completion`、`@requesting-code-review`。
- 仅做最小必要改动（DRY / YAGNI），不加兼容分支。
- 按 env 维禁止 Python for 循环；保持张量并行。
- 测试文件组织仿照 Isaac Lab：统一放在 `source/gs2_lab/test/<domain>/test_*.py`，按功能域分目录（如 `commands`、`config`）。
- 每个 Task 结束立即小步提交（frequent commits）。

### Task 1: 建立 Terrain-Adaptive Command 测试骨架

**Files:**
- Create: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py`
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/cfg.py`
- Test: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py`

**Step 1: Write the failing test**

```python
from gs2_lab.tasks.manager_based.locomotion.path.mdp.commands.cfg import (
    WaypointWindowTerrainAdaptiveCommandCfg,
)


def test_terrain_adaptive_cfg_defaults():
    cfg = WaypointWindowTerrainAdaptiveCommandCfg()
    assert cfg.terrain_follow_smoothing_enabled is True
    assert cfg.terrain_follow_smoothing_passes == 2
    assert cfg.terrain_follow_kernel == (0.2, 0.6, 0.2)
    assert cfg.terrain_follow_max_dz_per_step_m == 0.06
```

**Step 2: Run test to verify it fails**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py::test_terrain_adaptive_cfg_defaults -v`  
Expected: FAIL with import error for `WaypointWindowTerrainAdaptiveCommandCfg`.

**Step 3: Write minimal implementation**

```python
@configclass
class WaypointWindowTerrainAdaptiveCommandCfg(WaypointWindowBaseCommandCfg):
    class_type: type = MISSING
    terrain_nominal_clearance_range_m: tuple[float, float] = (0.30, 0.36)
    gap_min_width_m: float = 0.0
    gap_event_time_margin_s: float = 0.25
    gap_jump_amp_scale: float = 1.0
    gap_jump_amp_bias_m: float = 0.05
    gap_jump_amp_clamp_m: tuple[float, float] = (0.08, 0.30)
    gap_jump_sigma_scale: float = 1.0
    gap_jump_sigma_clamp_s: tuple[float, float] = (0.12, 0.5)
    terrain_follow_smoothing_enabled: bool = True
    terrain_follow_smoothing_passes: int = 2
    terrain_follow_kernel: tuple[float, float, float] = (0.2, 0.6, 0.2)
    terrain_follow_max_dz_per_step_m: float = 0.06
```

**Step 4: Run test to verify it passes**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py::test_terrain_adaptive_cfg_defaults -v`  
Expected: PASS.

**Step 5: Commit**

```bash
git add source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/cfg.py
git commit -m "feat: add terrain-adaptive command cfg defaults"
```

### Task 2: 新增 cfg 参数校验测试与实现

**Files:**
- Modify: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py`
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/cfg.py`
- Test: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py`

**Step 1: Write the failing test**

```python
import pytest

from gs2_lab.tasks.manager_based.locomotion.path.mdp.commands.cfg import (
    WaypointWindowTerrainAdaptiveCommandCfg,
)


def test_kernel_validation_rejects_negative_value():
    with pytest.raises(ValueError):
        WaypointWindowTerrainAdaptiveCommandCfg(terrain_follow_kernel=(0.2, -0.1, 0.9))
```

**Step 2: Run test to verify it fails**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py::test_kernel_validation_rejects_negative_value -v`  
Expected: FAIL because no validation is triggered.

**Step 3: Write minimal implementation**

```python
def __post_init__(self):
    super().__post_init__()
    if len(self.terrain_follow_kernel) != 3:
        raise ValueError("terrain_follow_kernel must have length 3")
    if any(v < 0.0 for v in self.terrain_follow_kernel):
        raise ValueError("terrain_follow_kernel must be non-negative")
    if sum(self.terrain_follow_kernel) <= 0.0:
        raise ValueError("terrain_follow_kernel sum must be > 0")
    if self.terrain_follow_smoothing_passes < 0:
        raise ValueError("terrain_follow_smoothing_passes must be >= 0")
    if self.terrain_follow_max_dz_per_step_m <= 0.0:
        raise ValueError("terrain_follow_max_dz_per_step_m must be > 0")
```

**Step 4: Run test to verify it passes**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py -v`  
Expected: PASS.

**Step 5: Commit**

```bash
git add source/gs2_lab/test/path/commands/test_terrain_adaptive_command_cfg.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/cfg.py
git commit -m "feat: add terrain-adaptive cfg validation rules"
```

### Task 3: 新增 Terrain-Adaptive Command 类并导出

**Files:**
- Create: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/__init__.py`
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/__init__.py`
- Test: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_import.py`

**Step 1: Write the failing test**

```python
from gs2_lab.tasks.manager_based.locomotion.path import mdp


def test_terrain_adaptive_command_is_exported():
    assert hasattr(mdp, "WaypointWindowTerrainAdaptiveCommand")
```

**Step 2: Run test to verify it fails**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_import.py::test_terrain_adaptive_command_is_exported -v`  
Expected: FAIL because class is not exported.

**Step 3: Write minimal implementation**

```python
class WaypointWindowTerrainAdaptiveCommand(WaypointWindowBaseCommand):
    """Terrain-follow + gap-event path-z generator for mixed terrains."""

    def _get_max_events(self) -> int:
        return 1

    def _compute_z_profile_for_resample(self, env_ids, path_world):
        # 1) terrain z query + hit mask
        # 2) z_raw = terrain_z + clearance
        # 3) optional smoothing + dz clamp
        # 4) detect first valid gap segment by miss mask
        # 5) add one gaussian positive bump event
        # 6) return z curve and diagnostics
        ...
```

**Step 4: Run test to verify it passes**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_import.py -v`  
Expected: PASS.

**Step 5: Commit**

```bash
git add source/gs2_lab/test/path/commands/test_terrain_adaptive_command_import.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/__init__.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/__init__.py
git commit -m "feat: add terrain-adaptive command skeleton and exports"
```

### Task 4: 完成 z 曲线算法（平滑、dz 限幅、gap 事件）

**Files:**
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`
- Modify: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py`
- Test: `source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py`

**Step 1: Write the failing test**

```python
def test_non_gap_profile_is_smoothed_and_limited():
    z_raw = torch.tensor([[0.0, 0.2, 0.0, 0.2, 0.0]])
    z_smooth = _smooth_and_limit(z_raw, kernel=(0.2, 0.6, 0.2), passes=2, max_dz=0.06)
    assert torch.max(torch.abs(z_smooth[:, 1:] - z_smooth[:, :-1])) <= 0.06 + 1e-6
```

**Step 2: Run test to verify it fails**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py::test_non_gap_profile_is_smoothed_and_limited -v`  
Expected: FAIL because helper is missing or dz bound is violated.

**Step 3: Write minimal implementation**

```python
def _smooth_and_limit(z_raw: torch.Tensor, kernel, passes: int, max_dz: float) -> torch.Tensor:
    # conv1d smoothing on time axis (batch-first), then cumulative dz clipping.
    ...

def _apply_single_gap_event(z_base: torch.Tensor, hit_mask: torch.Tensor, s: torch.Tensor, cfg):
    # detect first miss segment width/time center and add one gaussian bump.
    ...
```

**Step 4: Run test to verify it passes**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py -v`  
Expected: PASS.

**Step 5: Commit**

```bash
git add source/gs2_lab/test/path/commands/test_terrain_adaptive_command_algorithm.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py
git commit -m "feat: implement terrain-adaptive z profile generation"
```

### Task 5: 新增 Mixed Go2 环境配置文件

**Files:**
- Create: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/terrain_adaptive_env_cfg.py`
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/agents/rsl_rl_ppo_cfg.py`
- Test: `source/gs2_lab/test/path/config/test_terrain_adaptive_env_cfg_import.py`

**Step 1: Write the failing test**

```python
from gs2_lab.tasks.manager_based.locomotion.path.config.go2.terrain_adaptive_env_cfg import (
    UnitreeGo2PathTerrainAdaptiveEnvCfg,
)


def test_terrain_adaptive_env_cfg_importable():
    assert UnitreeGo2PathTerrainAdaptiveEnvCfg is not None
```

**Step 2: Run test to verify it fails**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/config/test_terrain_adaptive_env_cfg_import.py -v`  
Expected: FAIL due to missing file/class.

**Step 3: Write minimal implementation**

```python
TERRAIN_ADAPTIVE_MIXED_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.30),
        "ring_gap": terrain_gen.MeshGapTerrainCfg(proportion=0.14, gap_width_range=(0.0, 0.35), platform_width=3.0),
        "box": terrain_gen.MeshBoxTerrainCfg(proportion=0.14),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.14),
        "inverted_pyramid_stairs": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.14),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(proportion=0.14),
    }
)

class UnitreeGo2PathTerrainAdaptiveCommandsCfg(BaseCommandsCfg):
    waypoint_window = mdp.WaypointWindowTerrainAdaptiveCommandCfg(...)

class UnitreeGo2PathTerrainAdaptiveEnvCfg(LocomotionPathEnvCfg):
    ...
```

**Step 4: Run test to verify it passes**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/config/test_terrain_adaptive_env_cfg_import.py -v`  
Expected: PASS.

**Step 5: Commit**

```bash
git add source/gs2_lab/test/path/config/test_terrain_adaptive_env_cfg_import.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/terrain_adaptive_env_cfg.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/agents/rsl_rl_ppo_cfg.py
git commit -m "feat: add mixed terrain adaptive Go2 env config"
```

### Task 6: 注册新 Gym 任务 ID 并验证可发现性

**Files:**
- Modify: `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/__init__.py`
- Test: `source/gs2_lab/test/path/config/test_terrain_adaptive_registry.py`

**Step 1: Write the failing test**

```python
import gymnasium as gym


def test_terrain_adaptive_task_registered():
    assert "Gs2-Path-TerrainAdaptive-Unitree-Go2-v0" in gym.registry
```

**Step 2: Run test to verify it fails**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/config/test_terrain_adaptive_registry.py::test_terrain_adaptive_task_registered -v`  
Expected: FAIL because task IDs are not registered.

**Step 3: Write minimal implementation**

```python
gym.register(id="Gs2-Path-TerrainAdaptive-Unitree-Go2-v0", ...)
gym.register(id="Gs2-Path-TerrainAdaptive-Unitree-Go2-Play-v0", ...)
gym.register(id="Gs2-Path-TerrainAdaptive-Unitree-Go2-Debug-v0", ...)
```

**Step 4: Run test to verify it passes**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pytest source/gs2_lab/test/path/config/test_terrain_adaptive_registry.py -v`  
Expected: PASS.

**Step 5: Commit**

```bash
git add source/gs2_lab/test/path/config/test_terrain_adaptive_registry.py source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/__init__.py
git commit -m "feat: register terrain-adaptive Go2 tasks"
```

### Task 7: 运行仓库级验证与文档补充

**Files:**
- Modify: `docs/design/path_terrain_adaptive_mixed_design.md`（若实现细节有偏差，仅补充“as-built”说明）
- Modify: `docs/dev_log/2026-02-26.md`（记录验证结果）

**Step 1: Write the failing test**

```python
# N/A: integration verification task
```

**Step 2: Run test to verify it fails**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/list_envs.py --keyword Gs2-Path-TerrainAdaptive`  
Expected: 在注册完成前看不到目标任务 ID。

**Step 3: Write minimal implementation**

```python
# N/A
```

**Step 4: Run test to verify it passes**

Run: `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/list_envs.py --keyword Gs2-Path-TerrainAdaptive`  
Expected: 输出至少包含 3 个任务：Train/Play/Debug。

再运行：
- `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/zero_agent.py --task Gs2-Path-TerrainAdaptive-Unitree-Go2-v0 --num_envs 8`
- `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/random_agent.py --task Gs2-Path-TerrainAdaptive-Unitree-Go2-v0 --num_envs 8`

Expected:
- 进程在 30 秒内正常结束；
- 无 NaN/Inf 或 shape error；
- command debug 指标可读取（至少 `gap_detected_ratio`、`terrain_nominal_clearance_m`）。

**Step 5: Commit**

```bash
git add docs/design/path_terrain_adaptive_mixed_design.md docs/dev_log/2026-02-26.md
git commit -m "docs: record terrain-adaptive mixed validation notes"
```

## 手动训练与可视化命令（用户手动执行）

- `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/rsl_rl/train.py --task Gs2-Path-TerrainAdaptive-Unitree-Go2-v0`
- `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/rsl_rl/play.py --task Gs2-Path-TerrainAdaptive-Unitree-Go2-Play-v0`
- `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/zero_agent.py --task Gs2-Path-TerrainAdaptive-Unitree-Go2-Debug-v0 --num_envs 8`

## 完成定义（Definition of Done）

- 新 command 与 cfg 在 `mdp` 可导入，且参数校验单测通过。
- Mixed 环境配置、任务注册与 `list_envs` 可发现性通过。
- `zero_agent` 与 `random_agent` smoke test 通过。
- 不影响现有 `Gs2-Path-GapJump-*` 任务行为。

Plan complete and saved to `docs/plan/2026-02-26-path-terrain-adaptive-mixed-implementation-plan-zh.md`. Two execution options:

1. Subagent-Driven (this session) - I dispatch fresh subagent per task, review between tasks, fast iteration
2. Parallel Session (separate) - Open new session with executing-plans, batch execution with checkpoints

Which approach?
