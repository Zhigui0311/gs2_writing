# Path 任务“环形 Gap + 位置感知上凸 Command”设计草案（可行性分析）

> 状态：Draft（仅分析与方案，不含代码实现）
> 适用范围：`path` 系列任务（Go2），重点是 jump 相关训练信号与地形语义对齐

## 1. 目标与问题定义

期望设计：

1. 地形侧：基于 Isaac Lab `terrain_generator`，生成“以平地为主、局部有 gap”的子地形。
2. Gap 形态：在 `sub_terrain` 中心附近，按半径规则设置 gap（你提出的是圆环 gap 思路）。
3. Command 侧：每次 command resample 时，不再随机生成上凸（jump 事件），而是根据当前位置/路径与地形关系自动设置上凸。
4. 本草案暂不讨论下凹（dip）。

## 2. 可行性结论（先给结论）

结论：**可行，且可以分阶段低风险落地**。

- 地形生成可行：Isaac Lab 的 `TerrainGenerator` 支持 `sub_terrains` 混合采样，也支持自定义 sub-terrain function。
- 环形 Gap 表达可行：
  - 快速路线可先用内置 `MeshGapTerrainCfg`（方形环沟）验证机制；
  - 目标路线可新增自定义 mesh terrain function，精确做“圆环 gap”。
- command 位置感知可行：当前 `WaypointWindowCommand` 在 `_resample_command` 里已经构建完整路径与 z 事件；可在该阶段改为“按路径与 gap 位置关系”生成 jump 事件时间与幅值。
- 训练逻辑一致性可保证：reward 侧已按 `event_amp/event_mu_t/event_sigma_t` 做 jump 阶段门控，保留接口即可复用。

## 3. 基于现状的关键观察

当前 `path` 任务中：

1. 地形已使用 `terrain_generator`（walk 配置里是 `flat + random_rough` 混合）。
2. command 的 z 事件（jump/dip）当前由 `_sample_z_events()` 随机采样，和地形几何没有直接约束关系。
3. command 每次 resample 时会先生成一条完整 path（`path_xy_w/path_z_w/path_points_w`），因此具备“在同一步里做地形语义对齐”的计算条件。
4. 环境层可以拿到 `env_origins`、`terrain_levels`、`terrain_types`，可用于按每个 env 的地形实例做条件化。

## 4. 方案拆解

## 4.1 地形侧方案（环形 Gap）

建议分两层：

### A. 机制验证层（低成本）

- 使用 `MeshGapTerrainCfg` 作为“环状 gap 近似”（几何上是方形环沟）。
- 把 `sub_terrains` 配成“多数平地 + 少数 gap”。
- 先验证“地形语义 -> command 上凸触发”的训练闭环是否成立。

### B. 目标形态层（精确）

- 新增自定义 sub-terrain cfg + function（基于 trimesh），构建真正的圆环 gap：
  - 中央安全区（可站立）
  - 环形 gap 带（需要跨越）
  - 外圈平地（可落脚）
- 参数建议抽象为：
  - `ring_center_offset_xy`（可选，默认中心）
  - `ring_inner_radius_m`
  - `ring_width_m`
  - `gap_width_m`
  - `safe_zone_width_m`（可选）

## 4.2 Command 侧方案（位置感知上凸）

把“jump 事件时间”从随机改为路径驱动：

1. 在 resample 时拿到新 path 的 `path_xy_w`。
2. 用 `env_origin` 转换到子地形局部坐标，计算路径点到环中心的径向距离 `r(t)`。
3. 检测路径是否穿越 gap 带半径区间 `r in [r_inner, r_outer]`。
4. 若穿越：
  - 将 jump 事件中心 `mu_t` 对齐到“预计跨越时刻”（可在进入 gap 带前加一个 lead time）；
  - `event_amp > 0`，由固定值或区间采样；
  - `event_sigma_t` 用稳定窄范围。
5. 若不穿越：
  - `num_jumps = 0`（或 `event_active=False`），避免无意义起跳。

这样可把“何时起跳”与“前方是否有 gap”绑定，减少随机事件对学习目标的污染。

## 4.3 与现有 Reward 的兼容性

兼容性较好：

- 现有 jump 奖励已围绕 `event_amp/mu/sigma` 做阶段门控。
- 只要保留事件张量语义，上层 reward 不需要大改。
- 反而会因为事件更“地形一致”而提升奖励信号质量（尤其是 takeoff/flight/landing 相关项）。

## 5. 主要风险与对策

1. **地形与 command 参数“双源定义”漂移**
- 风险：环半径在地形侧改了，但 command 触发半径没同步。
- 对策：把环参数集中放到单一 cfg（或共享常量），command 只读取，不重复硬编码。

2. **路径不一定经过环形 gap，导致 jump 样本稀疏**
- 风险：如果随机路径常绕开 gap，jump 学习信号不足。
- 对策：
  - 提升 gap 地形占比；
  - 约束路径采样使其更易穿越环区；
  - 或在训练早期放宽“判定为穿越”的半径窗口。

3. **触发时机偏差（起跳过早/过晚）**
- 风险：`mu_t` 对齐不好会导致策略动作相位错位。
- 对策：引入可调 `lead_time_s`，并在 debug 可视化中同时画出 path、gap 带和 jump gate 位置做校准。

4. **jump 幅值过大导致 early training 不稳定**
- 风险：机器人早期直接失败，难以学到 flight。
- 对策：先小幅值 curriculum，再逐步增大；先保证“能过 gap”再追求速度与风格。

## 6. 建议参数起点（Go2，供第一轮实验）

以下是可执行的起始区间（不是最终定值）：

- 子地形尺寸：`12m x 12m`。
- 环形 gap 几何：
  - `platform_width_m`: `3.0`
  - `gap_width_m`: `0.25 ~ 0.45`
- command 上凸：
  - `jump_amplitude_m`: `0.10 ~ 0.18`（先保守）
  - `event_sigma_s`: `0.15 ~ 0.25`
  - `lead_time_s`: `0.20 ~ 0.40`

核心原则：**gap 宽与上凸幅值要成对调参**，目标是“可跳过但不能轻松跨过去”。

## 7. 分阶段实施建议（先机制后性能）

### Phase 1：机制验证

- 地形：平地 + `MeshGapTerrain`（近似环形 gap）。
- command：仅把 jump 触发改为位置感知（不动 dip）。
- 目标：验证“遇 gap 触发跳，不遇 gap 不跳”。

### Phase 2：几何升级

- 引入自定义圆环 gap sub-terrain。
- 加强 debug 可视化（gap 带边界 + path + jump 事件中心）。

### Phase 3：训练强化

- 做幅值/速度/gap 宽 curriculum。
- 优化通过率、flight 质量与稳定落地。

## 8. 验收指标（建议）

至少跟踪以下指标：

1. `jump intent precision`：有 gap 时触发 jump 的比例。
2. `jump intent recall`：需要跳时未触发的比例（越低越好）。
3. `gap crossing success rate`：跨 gap 成功率。
4. `false jump rate`：无坑场景误跳率。
5. `episode return` 与 `termination breakdown`（尤其是跌倒/非法接触）。

## 9. 最终建议

这个方案不是“能不能做”的问题，而是“先做哪一层”更关键：

- 先用内置地形做机制闭环，快速验证学习信号；
- 再升级到圆环 gap 几何精细化；
- 全程保持“地形参数与 command 触发参数同源”。

按照这个顺序推进，工程风险和调参成本会明显小于一步到位直接上完整复杂版本。
