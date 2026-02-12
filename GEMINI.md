# 项目上下文：GS2 Lab (Isaac Lab Extension)

## 项目概览
`gs2_lab` 是一个基于 Isaac Lab 的扩展模板项目，旨在为 Unitree Go2 等机器人开发强化学习 (RL) 训练环境。该项目独立于 Isaac Lab 核心库运行，支持自定义任务（如速度跟踪、路径跟随）和环境配置。

## 关键文件与目录
- **`source/gs2_lab/`**: Python 包源码。
    - **`gs2_lab/tasks/`**: 任务定义和注册。
        - **`manager_based/locomotion/`**: 基于管理器的运动控制任务。
            - **`velocity/`**: 速度跟踪任务配置。
            - **`path/`**: 路径跟随任务配置。
    - **`gs2_lab/tasks/.../mdp/`**: 马尔可夫决策过程 (MDP) 组件（奖励、观测、事件、终止条件）。
- **`scripts/`**: 运行脚本。
    - **`list_envs.py`**: 列出所有注册的 Gym 环境。
    - **`rsl_rl/train.py`**: 使用 RSL-RL 库启动 PPO 训练。
    - **`rsl_rl/play.py`**: 加载并运行训练好的模型检查点。
    - **`zero_agent.py` / `random_agent.py`**: 使用零动作或随机动作进行环境冒烟测试。
- **`logs/`**: 训练日志和检查点输出目录。

## 开发工作流

### 1. 安装与环境
确保已安装 Isaac Lab，并处于相应的 Python 环境（如 `conda activate isaaclab`）中。
注意：本项目建议使用 `conda env lab232` 环境。

```bash
# 安装本项目为可编辑模式
python -m pip install -e source/gs2_lab
```

### 2. 常用命令
**列出可用任务：**
```bash
python scripts/list_envs.py
```

**运行训练 (Training)：**
```bash
# 示例任务名：Gs2-Velocity-Rough-Unitree-Go2-v0
python scripts/rsl_rl/train.py --task <TASK_NAME> --num_envs 4096 --headless
```

**回放/推理 (Play/Inference)：**
```bash
# 加载最新的实验检查点
python scripts/rsl_rl/play.py --task <TASK_NAME> --num_envs 50
```

**环境测试 (Smoke Tests)：**
```bash
python scripts/zero_agent.py --task <TASK_NAME>
python scripts/random_agent.py --task <TASK_NAME>
```

**分析训练日志 (Analyze Logs)：**
```bash
python scripts/tools/analyze_rsl_rl_log.py logs/rsl_rl/<EXPERIMENT_DIR>
```

**代码质量检查 (Code Quality)：**
```bash
pre-commit run --all-files
# 或者手动运行 ruff
ruff check --fix .
ruff format .
```

## 编码规范与惯例
- **配置结构**: 使用 `configclass` 装饰器定义环境配置 (`EnvCfg`)。配置通常继承自 `ManagerBasedRLEnvCfg`。
- **MDP 组件**: 奖励、观测等逻辑通常在 `mdp` 子模块中定义，然后在 `EnvCfg` 中引用。
- **代码风格**: 
  - Python 3.10+
  - 行宽限制 120 字符
  - 使用 `snake_case` 命名函数/变量，`PascalCase` 命名类。
  - **重要**: 使用 PyTorch 张量并行操作（batch-first vectorization），严禁使用 Python 循环遍历环境。
- **语言**: 
  - **用户交流**: 简体中文 (Simplified Chinese)。每次对话第一句说“哈基米”。
  - **代码/文档**: 英文 (English)。

## 常见任务 ID 示例
- `Gs2-Velocity-Rough-Unitree-Go2-v0` (粗糙地形速度跟踪)
- `Gs2-Velocity-Flat-Unitree-Go2-v0` (平坦地形速度跟踪)
- `Gs2-Path-Flat-Unitree-Go2-v0` (平坦地形路径跟随)
- `Gs2-Path-Walk-Unitree-Go2-v0` (行走路径跟随)
- `Gs2-Path-Jump-Unitree-Go2-v0` (跳跃路径跟随)
