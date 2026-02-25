# Path 重构计划（Walk-First，v2.1）

## 1. 范围与当前优先级

本轮计划覆盖：

- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path`

约束：

- 保持现有文件结构（目录层级不改）。
- 机制层面允许“推倒重写”。
- **先做最小可运行 walk 实现**，jump 暂缓。
- symmetry 相关实现先不动，测试阶段先不启用。

参考文档：

- `docs/design/waypoints_command_spec.md`
- `docs/isaaclab_dev/terrain_in_isaaclab.md`
- `docs/isaaclab_dev/some_tips.md`

## 2. 强制决策（本轮直接采纳）

1. `mdp/commands.py` 旧逻辑基本全部删除（Bezier、投影、弧长 LUT 主体全部下线）。
2. command 类名按规范命名重做，不沿用旧命名。
3. `mdp/rewards.py` 旧奖励全部删除，只保留少量占位奖励函数。
4. `mdp/terminations.py` 按新机制重写。
5. `walk_env_cfg.py` 同步切到新 command/reward 机制。
6. `jump_env_cfg.py` 先清空为占位（本轮不实现 jump 训练机制）。
7. `rsl_rl_ppo_cfg.py` 基本不动（仅做必要的引用对齐）。
8. `mdp/symmetry` 本轮不改，但计划中保留后续跟踪项。

## 3. 命名对齐（旧 -> 新）

### 3.1 Command 类命名

- `WindowedPathCommand` -> `WaypointWindowCommand`
- `WindowedPathCommandCfg` -> `WaypointWindowCommandCfg`

说明：

- 新命名与规范术语对齐：`path`、`waypoint_window`、`path_time_ref`、`command_frame`。
- 旧命名/字段若影响外部引用，统一在同一 PR 内同步迁移。

### 3.2 关键状态命名（内部）

- `path_time_ref`
- `path_dt`
- `waypoint_dt`
- `speed_scale`
- `resample_period`
- `waypoint_window`
- `e_xy`
- `e_z`

## 4. 按文件的重构计划

### 4.1 `path/mdp/commands.py`（完全重写）

目标：

- 仅保留规范需要的 time-playback 管线。

实现骨架：

1. resample：生成整条 `path`（XY 顶点 + Z 时间剖面）。
2. 每步推进：`path_time_ref += speed_scale * dt`，并裁剪。
3. 每步采样：按 `waypoint_dt` 生成未来 `waypoint_window`。
4. 坐标变换：world -> `command_frame`（yaw-only）。
5. 输出：`(num_envs, num_waypoints * 3)` command buffer。
6. 诊断：`e_xy`、`e_z`。

硬性约束：

- 不允许按 env 的 Python 循环。
- 保留 finite/shape 检查。

### 4.2 `path/mdp/rewards.py`（先最小占位）

本轮策略：

- 删除旧奖励函数。
- 仅放 2-4 个占位奖励函数，先服务“能训练、能观察趋势”：
  - `waypoint_tracking_xy_exp`（基于 `e_xy`）
  - `waypoint_tracking_z_exp`（基于 `e_z`）
  - `path_progress_reward`（基于新播放进度）

说明：

- 奖励设计细节后续单独讨论，不在本轮定版。

### 4.3 `path/mdp/terminations.py`（按新机制）

保留最小必要终止项：

- `path_tracking_limit`（基于 `e_xy/e_z` 阈值）
- `time_out`（沿用现有框架机制）
- 可选：`invalid_command`（出现 NaN/Inf 时终止）

### 4.4 `path/config/go2/walk_env_cfg.py`

同步调整：

- 引用新的 command cfg 类名与参数面。
- 仅接入占位奖励项（可训练最小集）。
- curriculum 先最简化，避免耦合旧字段。
- 确保 Walk / Walk-Play / Walk-Debug 能实例化。

### 4.5 `path/config/go2/jump_env_cfg.py`

本轮处理：

- 删除现有 jump 机制内容，保留最小占位骨架（TODO）。
- 不作为本轮验证目标。

配套注册影响（计划内）：

- 在 `path/config/go2/__init__.py` 临时下线 jump 相关 task 注册，避免未完成配置影响最小实现联调。

### 4.6 `path/config/go2/agents/rsl_rl_ppo_cfg.py`

策略：

- 基本保持不变。
- 仅在引用名变化时做必要修正。
- 本轮不做 PPO 超参数调优。

### 4.7 `path/mdp/symmetry/*`

本轮：

- 不改代码。
- 测试阶段不启用 symmetry task。

后续关注项：

- command 语义改动后，检查对称增强函数的观测/动作映射是否仍正确。

## 5. 分阶段执行（Walk-First）

### Phase A：接口重命名与旧逻辑下线

- 完成 command 类重命名与引用迁移。
- 删除旧 Bezier/投影相关核心逻辑。

验收：

- import 与 task 实例化不因类名迁移报错。

### Phase B：最小 command 管线打通

- 实现完整 time-playback + waypoint_window 输出。
- 产出 `e_xy/e_z` 诊断。

验收：

- command shape 正确，短跑无 NaN/Inf。

### Phase C：最小 reward/termination + walk cfg 对齐

- 写入占位奖励函数并在 walk cfg 接线。
- 终止条件切到新诊断量。

验收：

- walk 任务可运行 zero/random smoke。

### Phase D：收敛性初筛（仅 walk）

- 小规模短训看趋势与稳定性。
- 记录需要二次设计的奖励问题清单。

验收：

- 训练不会立即崩溃，可得到基础可学习信号。

### Phase E：后续（不在本轮）

- jump 机制重建。
- symmetry 适配审查与恢复测试。

## 6. 风险与缓解

风险：

1. 类名迁移遗漏导致配置/注册断裂。
2. command 时间裁剪与插值边界错误导致窗口跳变。
3. 占位奖励过弱或冲突导致训练无信号。
4. jump 注册未同步下线导致导入错误。

缓解：

- 同步修改 `path_env_cfg.py`、`walk_env_cfg.py`、`config/go2/__init__.py` 的引用。
- 在 command 更新处加入断言与日志指标。
- 先用 walk-only 任务打通再扩展 jump。

## 7. 本轮手动验证命令（仅 walk）

1. `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/list_envs.py --keyword Gs2-Path-Walk`
2. `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/zero_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8`
3. `source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8`
4. 用户手动短训：`source .ai/gs2_runtime.env && timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/rsl_rl/train.py --task Gs2-Path-Walk-Unitree-Go2-v0`

