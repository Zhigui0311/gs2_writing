# 路径地形自适应 Command（Mixed）设计

## 1. 目标

设计并实现一个新的路径 command 和新的 Go2 环境配置，使其能够在混合地形（gap、高台类结构、台阶、斜坡）上泛化，且 **不在 command 逻辑中显式按地形类型分支**。

当前选择的目标方案：**Mixed**。

核心原则：
- 保持现有 XY 随机游走采样行为。
- 基于地形高度采样生成 Z 路径。
- gap 触发保持当前规则（基于 raycast miss）。
- 非 gap 地形沿地形跟随，并进行平滑，避免台阶处垂向命令过陡。

## 2. 范围

包含：
- 在 `mdp/commands` 下新增 command（继承 `WaypointWindowBaseCommand`）。
- 在 `mdp/commands/cfg.py` 中新增对应配置类。
- 在 `config/go2` 下新增环境配置文件（不改变现有 GapJump 任务行为）。
- 新增 Gym 任务注册（train/play/debug，及可选 symmetry 变体）。
- 针对混合地形放宽终止和奖励参数。

不包含：
- 自动执行 RL 训练。
- 重构全部历史任务。
- 在 command 中引入显式地形类型状态机。

## 3. 可行性说明

现有架构已将流程拆分为：
1. XY 路径生成（base command 的 `_resample_command`），
2. 策略相关 Z 曲线生成（`_compute_z_profile_for_resample`）。

因此新 command 可以复用主流程，仅替换地形查询与 Z 策略部分。

另外，Isaac Lab 的地形生成（包括 height-field）最终会转为 mesh 再导入场景，因此当前基于 mesh 的 raycast 方案可同时适用于 trimesh 子地形与 height-field 派生地形。

## 4. Command 设计

## 4.1 新 command 类

建议类名：
- `WaypointWindowTerrainAdaptiveCommand`

文件位置：
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/mdp/commands/terrain_adaptive.py`

要求：
- 继承 `WaypointWindowBaseCommand`。
- 复用 `gap_adaptive.py` 的 terrain mesh 获取与 raycast 查询逻辑。
- 初版保留单事件槽位（`_get_max_events() -> 1`）用于 gap 跳跃上凸事件。

## 4.2 Z 曲线生成流程

每次 resample 对每个 env 的流程：
1. 查询所有有效顶点的 `terrain_z` 与 `terrain_hit_mask`。
2. 从 cfg 采样 `terrain_nominal_clearance_m`。
3. 构造原始 base 路径：
   - `z_raw = terrain_z + clearance`
4. 对非 gap 基线进行平滑：
   - 对顶点序列应用 1D 时序平滑核（如 `[0.2, 0.6, 0.2]`，1-2 次）。
   - 对相邻步施加 `dz` 限幅（`|z[k+1]-z[k]| <= max_dz_per_step`），降低台阶边缘尖跳。
5. 用当前规则检测 gap：
   - `gap_mask = (~terrain_hit_mask) & valid_vertices`
   - 根据 XY 弧长找到首个 gap 段及其宽度。
6. 若为有效 gap：
   - 生成一个正向高斯事件（与当前 `gap_adaptive` 公式一致）。
7. 最终路径：
   - `path_z = z_base_smooth + z_event`

这样可在保留 gap 行为的同时，使非 gap 区域自然贴合地形。

## 4.3 Gap 逻辑

初版保持现状：
- 不做地形类型判断。
- gap 仅由 raycast miss 推断。
- 仅支持单 gap 事件槽位。

理由：
- 相比现有 gap command 变更最小。
- 可快速验证、对比与回归。
- 后续若出现问题，再增补高度突变规则或多 gap 支持。

## 4.4 向量化约束

所有运算保持批量张量化：
- 不对 env 维度写 Python for 循环。
- 若做时序 `dz` 裁剪，可沿时间维 `k` 迭代（与现有 XY 积分风格一致），但 env 维仍并行。

## 4.5 指标

建议保留并扩展策略指标：
- `terrain_nominal_clearance_m`
- `gap_detected_ratio`
- `gap_jump_active_ratio`
- `gap_width_mean_m`
- `terrain_follow_smooth_delta_mean_m`（可选，表示 `|z_raw-z_smooth|` 均值）

## 5. 配置设计

## 5.1 新 cfg 类

建议新增：
- `WaypointWindowTerrainAdaptiveCommandCfg`

继承：
- `WaypointWindowBaseCommandCfg`

字段建议（初版）：
- 地形查询 / gap 参数（与 `WaypointWindowGapAdaptiveCommandCfg` 对齐或兼容）：
  - `terrain_nominal_clearance_range_m=(0.30, 0.36)`
  - `gap_min_width_m=0.0`
  - `gap_event_time_margin_s=0.25`
  - `gap_jump_amp_scale=1.0`
  - `gap_jump_amp_bias_m=0.05`
  - `gap_jump_amp_clamp_m=(0.08, 0.30)`
  - `gap_jump_sigma_scale=1.0`
  - `gap_jump_sigma_clamp_s=(0.12, 0.5)`
- 平滑参数（新增）：
  - `terrain_follow_smoothing_enabled=True`
  - `terrain_follow_smoothing_passes=2`
  - `terrain_follow_kernel=(0.2, 0.6, 0.2)`
  - `terrain_follow_max_dz_per_step_m=0.06`

校验规则：
- kernel 长度为 3，元素非负，且和大于 0。
- passes >= 0。
- `terrain_follow_max_dz_per_step_m > 0`。

## 6. 新 Mixed 环境配置

## 6.1 新环境文件

创建：
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/terrain_adaptive_env_cfg.py`

不修改现有 `gap_jump_env_cfg.py` 行为。

## 6.2 地形池（Mixed）

推荐初始混合地形：
- `flat`（稳定锚点）
- `ring_gap`（`MeshGapTerrainCfg`）
- `box`（`MeshBoxTerrainCfg`，模拟高台类高度变化）
- `pyramid_stairs`（`MeshPyramidStairsTerrainCfg`）
- `inverted_pyramid_stairs`（`MeshInvertedPyramidStairsTerrainCfg`）
- `hf_pyramid_slope`（`HfPyramidSlopedTerrainCfg`，提供连续斜坡）

说明：
- 比例建议均衡（如 flat 占 0.25~0.35，其余分摊）。
- 早期难度保持中等，依赖 curriculum 逐步提升。

## 6.3 环境中的 command 默认值

在 `CommandsCfg` 中使用新 command 类/配置：
- `path_dt=0.10`，`waypoint_dt=0.20`，`num_waypoints=12`
- `path_duration_s_range=(8.0, 8.0)`
- `xy_speed_range_m_s=(0.2, 1.0)`
- `xy_accel_max_m_s2=0.8`
- `yaw_rate_max_rad_s=1.2`
- `terrain_height_query_enabled=True`

## 6.4 终止与奖励放宽

相对于当前 gap-jump 默认值，混合地形建议放宽：
- `terminations.path_limit.max_xy_error`: `0.8 -> 1.2`
- `terminations.path_limit.max_z_error`: `0.2 -> 0.45`

奖励调整建议：
- 增大 `track_path_z_exp.std`（如 `0.10 -> 0.16`）
- 保持 `path_progress` 为主驱动项
- 保留姿态/接触类惩罚，但避免对瞬时垂向误差惩罚过重

## 7. 注册方案

在 `config/go2/__init__.py` 新增任务 ID，例如：
- `Gs2-Path-TerrainAdaptive-Unitree-Go2-v0`
- `Gs2-Path-TerrainAdaptive-Unitree-Go2-Play-v0`
- `Gs2-Path-TerrainAdaptive-Unitree-Go2-Debug-v0`

如 runner cfg 就绪，可按现有命名模式补充 symmetry 变体。

## 8. 实施清单

1. 新增 command 文件 `terrain_adaptive.py`。
2. 在 `commands/cfg.py` 新增 cfg 类。
3. 在 `commands/__init__.py` 与上层 `mdp/__init__.py` 导出新类/新 cfg。
4. 新增 `terrain_adaptive_env_cfg.py` 并定义 mixed 地形生成器。
5. 在 `config/go2/__init__.py` 注册新任务 ID。
6. 接入 PPO runner cfg 入口（初版可复用最相近 runner）。
7. 用 `scripts/list_envs.py` 验证注册。
8. 用 `zero_agent.py` 与 `random_agent.py` 对新任务做 smoke test。

## 9. 验证计划

必做快速检查：
1. 列出环境并确认新任务 ID 出现。
2. 对新任务运行 `zero_agent.py`（小 `num_envs`）。
3. 对新任务运行 `random_agent.py`（小 `num_envs`）。
4. 开启 debug 配置并可视化检查：
   - 非 gap 区域路径能平滑贴地；
   - gap 区域能出现上凸事件。

建议验收标准：
- command buffer 无非有限值。
- raycast miss ratio 可解释且稳定。
- stairs/box/slope 上不会在每个边缘点出现剧烈 z 振荡。
- gap 上跳跃峰值位置与 gap 段中心基本一致。

## 10. 风险与缓解

风险 1：平滑过强导致台阶特征被抹平。  
- 缓解：将 passes/kernel/max_dz 参数化，通过 debug 可视化调参。

风险 2：仅 miss 规则可能有 gap 漏检。  
- 缓解：v1 先保持现规则；若出现问题，再加高度突变兜底。

风险 3：地形多样性骤增导致训练不稳。  
- 缓解：启用 curriculum、保留足够 flat 比例、并在早期放宽终止与 z 跟踪约束。

## 11. 后续扩展（不在 v1）

- 多 gap 事件支持（`max_events > 1`）。
- gap 混合检测（miss + 高度突变）。
- 基于局部坡度的 clearance 自适应。
- 训练过程中逐步提升非平地比例的课程策略。
