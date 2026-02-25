# IsaacLab 地形与 env_origins 总结（含坐标系注意事项）

## 1) 平坦地形（`terrain_type="plane"`）

- 区域划分方式
  - `plane` 分支：导入 ground plane 后调用 `configure_env_origins()`，不传 `origins`，因此走网格分配。
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:108`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:112`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:306`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:312`

- 行列（`num_rows`, `num_cols`）
  - 自动计算，不是手动设置：
  - `num_rows = ceil(num_envs / int(sqrt(num_envs)))`
  - `num_cols = ceil(num_envs / num_rows)`
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:361`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:362`

- `env_spacing` 含义
  - 平地下用于网格中心点间距（x/y）。
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:366`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:367`
  - 来自 scene，并注入 terrain cfg：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/scene/interactive_scene.py:740`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/scene/interactive_scene.py:741`

- 平地本体尺寸
  - ground plane 默认 `size=(2.0e6, 2.0e6)`。
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:188`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:194`

---

## 2) Rough 地形（`terrain_type="generator"` + `ROUGH_TERRAINS_CFG`）

- 区域划分方式
  - `TerrainGenerator` 先生成 `terrain_origins[num_rows, num_cols, 3]`。
  - `TerrainImporter` 在 generator 分支默认使用这些 `terrain_origins` 给每个 env 分配 origin（而不是平地网格公式）。
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:84`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:93`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:95`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer_cfg.py:72`

- 行列（`num_rows`, `num_cols`）
  - 在 rough 配置中显式定义：`num_rows=10`, `num_cols=20`。
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/config/rough.py:15`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/config/rough.py:16`

- 每个 rough 子区域大小
  - `size=(8.0, 8.0)`（每个 sub-terrain 的 x/y 尺寸，单位米）。
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/config/rough.py:13`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_generator_cfg.py:53`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_generator_cfg.py:54`
  - 子地形放置公式：
  - `x = (row + 0.5) * size[0]`, `y = (col + 0.5) * size[1]`
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_generator.py:335`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_generator.py:340`

- `env_spacing` 在 rough 下
  - 默认 `use_terrain_origins=True`，所以 rough 下通常不走 `env_spacing` 的网格分配。
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer_cfg.py:72`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:93`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/terrains/terrain_importer.py:356`

---

## 3) 重点补充：`env_origins` 与坐标系（全局 vs env 局部）

- `env.scene.env_origins` 的来源
  - 若有 terrain（你这里有），返回 `terrain.env_origins`；否则返回 cloner 的默认 env origins。
  - 参考：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/scene/interactive_scene.py:367`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/scene/interactive_scene.py:370`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/scene/interactive_scene.py:372`

- 坐标换算规则（实用结论）
  - 全局坐标（world）= 局部坐标（env frame）+ `env_origins`
  - 局部坐标（env frame）= 全局坐标（world）- `env_origins`

- 框架中“加/减 `env_origins`”的直接证据
  - 写入仿真时，若给的是相对坐标，会加 `env_origins`：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/scene/interactive_scene.py:516`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/scene/interactive_scene.py:528`
  - 读取状态时，若要相对坐标，会减 `env_origins`：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/scene/interactive_scene.py:625`
  - 常用观测 `root_pos_w` 实际返回的是相对 env 原点的位置（减过 `env_origins`）：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/envs/mdp/observations.py:84`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/envs/mdp/observations.py:88`
  - reset/root state 常见写法是 `default_root_state + env_origins + 随机扰动`：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/envs/mdp/events.py:1104`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/envs/mdp/events.py:1156`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/envs/mdp/events.py:1372`
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/envs/mdp/events.py:1380`

- 在 locomotion velocity 里的影响
  - curriculum 距离是用 `root_pos_w - env_origins` 算“相对本 env 起点”的行进距离：
    - `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/curriculums.py:47`
  - 如果你直接拿 `root_pos_w`（全局）做阈值而不减 `env_origins`，多 env 时会把“地图上的绝对位置”与“单 env 内相对位移”混在一起，结果会偏。

- 给其他 AI 的一句话准则
  - 任何“每个 env 内应一致”的几何量（位移、目标点、局部边界）优先在 `env` 局部坐标里算（先减 `env_origins`）。
  - 任何“对全局地图定义”的量（全局越界、全局障碍位置）用 world 坐标算。
