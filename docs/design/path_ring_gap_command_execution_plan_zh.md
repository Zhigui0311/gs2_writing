# Path Ring Gap Command 执行方案（分步实施）

## 1. 背景与目标
- 统一术语与命名：本项目中与该任务相关的 `pit` 命名全部改为 `gap`。
- 地形语义对齐 IsaacLab：采用 `MeshGapTerrainCfg`，不再使用 pit 下陷语义。
- Command 目标：先生成 `XY` 路径，再根据地形查询 `Z`，并在 gap 场景自动生成 jump 事件。
- 性能目标：采用批量 raycast 与 mesh 缓存，避免逐环境循环。

## 2. 范围与非范围
- 范围：`path` 任务（walk/jump/gapjump）相关 terrain 命名、command 逻辑、配置、文档。
- 非范围：训练参数大规模调优、奖励体系重设计、UI/可视化系统重构。

## 3. 关键决策（已确定）
- 地形实现：使用内置 `MeshGapTerrainCfg`。
- 命名范围：代码与文档文件名统一改为 gap。
- jump 驱动：按 gap 宽度主导。
- 地形参数：`platform_width=3.0`，`sub_terrain size=(12, 12)`。
- 默认行为：新模式默认启用（同时保留 legacy 回退开关）。

## 4. 分步执行计划

### Step 1：命名与文件重构（Pit -> Gap）
- 修改点：地形文件名、类名、配置字段名、导出名、文档文件名。
- 产出：仓库内与该任务相关命名统一为 gap。
- 验收：`rg` 搜索不再出现旧的项目内 pit 命名残留（说明性文档除外）。

### Step 2：地形配置切换到 MeshGap
- 修改点：`gap_jump_env_cfg.py` 中 terrain 子地形改为 `MeshGapTerrainCfg`。
- 参数：`size=(12,12)`，`platform_width=3.0`，配置 `gap_width_range`。
- 产出：地形语义从“深坑”变为“断开缝隙”。
- 验收：debug 可视化中可见中心平台+环状间隙结构。

### Step 3：Command 接入高效 Raycast 高度查询
- 修改点：`WaypointWindowCommand` 初始化 mesh 缓存；resample 时批量 raycast。
- 原则：仅张量并行，不按 env 写 Python 循环。
- 产出：可按 `path_xy_w` 批量获得地形高度或 gap miss-hit 信息。
- 验收：无 `nan/inf` 泄漏，且耗时可控。

### Step 4：Gap 感知跳跃事件生成
- 修改点：新增 gap 检测与事件参数生成逻辑。
- 规则：`event_amp/event_mu_t/event_sigma_t` 由 gap 宽度主导计算并 clamp。
- 产出：遇 gap 触发跳跃，不遇 gap 不触发。
- 验收：`event_active_mask` 与 gap 区域对齐，误触发率可接受。

### Step 5：Z 合成与窗口一致性
- 修改点：统一 `path_z` 与 `window_z` 的来源，避免“路径与窗口两套公式”。
- 规则：`path_z = terrain_z + nominal_clearance + event_z`。
- 产出：command/debug/reward 使用一致的 Z 参考。
- 验收：轨迹显示与 reward 观测一致，无明显相位错位。

### Step 6：任务配置与默认策略落地
- 修改点：walk/jump/gapjump 默认启用 terrain-adaptive；保留 legacy 切换项。
- 产出：可按任务快速切换新旧模式做 A/B 对照。
- 验收：三个任务均可正常注册与运行。

### Step 7：验证、回归与文档收尾
- 修改点：执行 list_envs / zero_agent / random_agent 冒烟验证；同步设计文档与参数说明。
- 产出：可复现的验证记录与最终文档版本。
- 验收：主要任务无报错，行为符合预期，文档可指导后续训练。

## 5. 重要接口/配置变更清单
- 新增或重命名 command cfg：
`z_profile_mode`、`terrain_nominal_clearance_range_m`、`terrain_raycast_start_height_m`、`terrain_raycast_max_dist_m`、`gap_min_width_m`、`gap_jump_*`
- terrain 命名：
`ring_pit` -> `ring_gap`，`HfRingPit...` -> `...Gap...`
- 参数语义：
`pit_depth` 相关字段下线，改为 `gap_width` 主导。

## 6. 测试场景
1. 环境注册测试：`list_envs.py` 检查 path 任务完整性。
2. 基础冒烟：walk/jump/gapjump 的 `zero_agent.py`。
3. 随机动作冒烟：walk/jump/gapjump 的 `random_agent.py`。
4. 行为校验：gap 存在时事件触发；平地不误触发。
5. 数值稳定性：command 输出无非有限值。

## 7. 假设与默认值
- 以 IsaacLab 的 gap 标准语义为准，不保留 pit 几何。
- 先保证机制闭环，再做参数精调。
- 训练脚本 `train.py/play.py` 不由 AI 自动执行。

## 8. Step 4-6 落地基线（2026-02-25）
- Step 4（Gap 感知事件）：
  - `z_profile_mode="terrain_gap_adaptive"` 时，基于 `terrain_hit_mask/path_valid_mask` 仅提取首个有效 gap 段。
  - 一个 gap 只生成一个 jump 事件（写入事件槽 0），其余事件槽清零。
  - `gap_width` 不足 `gap_min_width_m` 时不触发 jump（事件全部 inactive）。
- Step 5（Z 统一）：
  - 统一路径 z 合成：`path_z = path_base_z + event_z`。
  - adaptive 模式下 `path_base_z = terrain_z + terrain_nominal_clearance`。
  - `window_z` 与 debug 轨迹 z 都改为直接插值 `path_z_w`，不再单独用 `path_base_height + event_z`。
  - `jump_peak_height_tracking_exp` 的基准高度对齐到 `terrain_z_now + terrain_nominal_clearance`。
- Step 6（默认策略）：
  - walk/jump/gapjump 默认均设为 `terrain_gap_adaptive`，并启用 `terrain_height_query_enabled=True`。
  - 统一首版参数：`gap_min_width_m=0.10`、`gap_event_time_margin_s=0.25`、
    `gap_jump_amp_scale=0.70`、`gap_jump_amp_bias_m=0.02`、
    `gap_jump_amp_clamp_m=(0.08,0.30)`、`gap_jump_sigma_scale=0.45`、
    `gap_jump_sigma_clamp_s=(0.12,0.35)`。
- legacy 回退：
  - 保留 `z_profile_mode="legacy_random"` 作为 A/B 和故障回滚开关。
