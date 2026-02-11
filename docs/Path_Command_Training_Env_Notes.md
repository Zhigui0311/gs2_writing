# 说明文档 — Path Command 训练环境（要点提炼 + 实施规划）

- 来源对话：`docs/MoE_Geometry_as_Skill_Selector_Chat_Transcript.md`
- 本文范围：只讨论训练环境与 MDP 搭建
- 暂不展开：MoE 结构设计、蒸馏与部署压缩
- 当前机器人设定：Go2，策略输出关节目标位置，再经 PD 控制执行

---

## 1) 从对话中提炼出的环境需求

### 1.1 指令接口（已确定）

- 策略接收未来窗口 `N` 个 waypoint：
  - `p_i = [x_i, y_i, z_i_rel]`, `i = 0..N-1`
- `x_i, y_i` 是相对位置（base-centric）。
- `z_i_rel` 是相对高度（不是世界绝对高度）。
- command 不包含 `yaw` 维度。
- 技能调控依赖 path 几何形状本身。

### 1.2 坐标语义

- command 使用以机器人 base 为中心的表示。
- `z` 的“上下”语义要和重力方向一致，避免 roll/pitch 时语义漂移。
- 实现上可参考 IsaacLab 的 world 到 base 转换流程，但确保 `z` 语义稳定。

### 1.3 时间与进度假设

- 不在 command 中显式提供时间戳。
- waypoint 采用等弧长采样（arc-length）：
  - 近似满足 `||p_{i+1} - p_i||` 恒定
  - 索引 `i` 表示“路径进度”而非“未来时间”
- 执行时序由本体状态（速度等）与窗口几何共同决定。

### 1.4 指令分布要求

- 不能让“地形”成为技能触发的唯一来源。
- 即使平地训练，也必须大量采样非平直 path。
- 最小形状家族建议：
  - `FLAT`
  - `BUMP(L, H)`（上凸）
  - `DIP(L, H)`（下凹）
  - `CURVE(R)`（平面转弯；小半径可近似原地转）

### 1.5 奖励层面的环境约束

- 保留通用 locomotion 健康项：
  - 直立稳定、跌倒约束、动作平滑、能耗/关节正则
- 加入 path 相关任务项：
  - 局部 `x,y` 跟踪
  - `z_rel` 轮廓跟踪
- 对“跳跃类稀有行为”建议做 command-shape 条件加权，提高可学习性。

### 1.6 关键限制说明

- 在不提供 yaw command 的前提下，严格“原地旋转到某角度且位置不变”是欠约束问题。
- 环境中可通过紧凑曲线模板近似实现，并通过奖励抑制 crab-walk。

---

## 2) 代码参考映射（你指定的三处）

### 2.1 IsaacLab command 模块（重点参考）

参考文件：
- `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/envs/mdp/commands/pose_2d_command.py`
- `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/envs/mdp/commands/pose_command.py`
- `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab/isaaclab/envs/mdp/commands/commands_cfg.py`

可复用模式：
- 自定义 `CommandTerm`，包含：
  - command buffer（内部世界系 + 输出 base 系）
  - `_resample_command(env_ids)`
  - `_update_command()`
  - `_update_metrics()`
  - debug 可视化接口
- 配套 `CommandTermCfg`：
  - 采样范围 `Ranges`
  - `resampling_time_range`
  - marker/debug 配置

### 2.2 IsaacLab navigation 任务（reward/observation 组织）

参考文件：
- `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/navigation/config/anymal_c/navigation_env_cfg.py`
- `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/navigation/mdp/rewards.py`

可复用模式：
- observation 中通过 `mdp.generated_commands` 读取 command。
- reward 中通过 `env.command_manager.get_command(command_name)` 访问 command。
- 先做简洁可训闭环，再逐步加复杂项。

### 2.3 本仓库 velocity 任务（目录与配置组织）

参考文件：
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/velocity/mdp/rewards.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/velocity/mdp/terminations.py`
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/velocity/config/go2/*.py`

建议镜像模式：
- `base env cfg -> go2 rough/flat override -> play variant`
- `mdp/__init__.py` 做统一导出
- `config/go2/__init__.py` 里完成 gym 注册

---

## 3) `path` 任务实施阶段规划

### Phase A：任务骨架与注册

目标产物：
- 新建并完善：
  - `path/path_env_cfg.py`
  - `path/mdp/{__init__.py,rewards.py,terminations.py,curriculums.py,commands.py}`
  - `path/config/go2/{rough_env_cfg.py,flat_env_cfg.py,agents/...}`
  - `path/config/go2/__init__.py` 中的 task ID 注册

验收标准：
- `python scripts/list_envs.py` 能列出 path 任务
- `python scripts/zero_agent.py --task <path-task-id>` 可运行

### Phase B：最小 PathCommand

目标产物：
- 实现 `WindowedPathCommand`：
  - 支持 `FLAT/BUMP/DIP/CURVE` 采样
  - 输出等弧长未来窗口 `[N,3]`
  - command 输出到 base-centric 表示
- 增加 debug 可视化（查看 path 与窗口）

验收标准：
- command 维度稳定且 observation 对齐
- 可视化形状与采样参数一致

### Phase C：最小可训练 MDP 闭环

目标产物：
- observation：从 velocity 任务迁移并接入 path window
- reward：先实现两个核心任务项
  - 局部 `x,y` 跟踪
  - `z_rel` 跟踪
- terminations/events：先复用 velocity 的稳定配置

验收标准：
- `python scripts/random_agent.py --task <path-task-id>` 可稳定跑
- 短训练能写日志到 `logs/rsl_rl/...`

### Phase D：课程与分布平衡

目标产物：
- command curriculum：
  - `BUMP/DIP` 幅值、坡度逐步增大
  - 非平直 shape 占比逐步提升
- 可选奖励塑形：
  - 高曲率时抑制侧移，减少 crab-walk

验收标准：
- 不退化为只会平地直行
- 在平地上对 `FLAT/BUMP/DIP` 命令表现出可区分行为

---

## 4) 下一步直接执行清单

1. 先完成 `path` 任务的 ID 注册和文件骨架。
2. 实现 `CommandCfg + WindowedPathCommand`。
3. 接 observation（`mdp.generated_commands`）并打通输入维度。
4. 先落地 `x,y` 与 `z_rel` 两个 tracking reward。
5. 复用 velocity 的 termination/event，先通过 smoke test。
6. 加 `BUMP/DIP/CURVE` 分布与 debug 可视化，准备进入短训练验证。

---

## 5) Implemented Defaults (Skill Split + Region Sampling)

- Path command now uses env-local geometry as primary storage:
  - `path_points_e` is generated and tracked in env frame.
  - world points are derived as `path_points_w = path_points_e + env_origins`.
- Endpoint/control points are sampled inside each env region (not robot local frame).
- Sampling region now directly follows terrain region size (no extra margin/shrunk sub-region config).
- Path sampling is fully batched across envs with no per-env Python loop.
- `max_sampling_attempts=64` is used for event-center separation sampling (rule provider side).
- Fallback straight-path is used only if a sampled curve becomes degenerate (near-zero path length).
- Path defaults remain `path_length_m=6.0`, while scene spacing is updated to `env_spacing=8.0`.
- Vertical profile controls use event-count API:
  - walk: `num_bumps=0`, `num_dips=0`
  - jump: `num_bumps=1`, `num_dips=0`
  - `event_u_min=0.25`, `event_u_max=0.75` for jump skill configs.
- Skill-based task IDs:
  - `Gs2-Path-Walk-Unitree-Go2-v0`
  - `Gs2-Path-Walk-Unitree-Go2-Play-v0`
  - `Gs2-Path-Jump-Unitree-Go2-v0`
  - `Gs2-Path-Jump-Unitree-Go2-Play-v0`
- Legacy compatibility aliases are retained:
  - `Gs2-Path-Flat-Unitree-Go2-v0`
  - `Gs2-Path-Flat-Unitree-Go2-Play-v0`
