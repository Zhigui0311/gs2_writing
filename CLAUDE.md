# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an Isaac Lab extension (`gs2_lab`) for manager-based RL locomotion tasks. It implements **path-conditioned locomotion** where robots track curved 3D paths with jumping/dipping events, rather than simple velocity commands.

## Project Structure

- `source/gs2_lab/gs2_lab/`: Main Python package (task registration, environment config, MDP logic, agent configs)
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/velocity/`: Velocity task implementation
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/`: Path task implementation (primary focus)
- `source/gs2_lab/config/extension.toml`: Extension metadata
- `scripts/`: Runnable utilities (`rsl_rl/train.py`, `rsl_rl/play.py`, `zero_agent.py`, `random_agent.py`, `tools/`)
- `pyproject.toml` and `.pre-commit-config.yaml`: Lint/format/type-check settings

## Runtime Configuration (Required)

Before executing any Python commands, AI must read `.ai/gs2_runtime.env`:

- `GS2_RUNTIME_MODE`: `conda` or `docker`
- `GS2_CONDA_ENV`: Conda environment name (if conda mode)
- `GS2_PYTHON_CMD`: Python entrypoint command to use

**Initialization flow:**
1. Read `.ai/gs2_runtime.env`
2. If missing or any required key is missing, ask the user and write the file
3. Use `GS2_PYTHON_CMD` from this cache as the **only** Python entrypoint
4. Do not silently overwrite a user-provided `GS2_PYTHON_CMD`

**Value constraints:**
- If `GS2_RUNTIME_MODE=conda`, `GS2_CONDA_ENV` must be non-empty and `GS2_PYTHON_CMD` should be `conda run -n <env> python`
- If `GS2_RUNTIME_MODE=docker`, `GS2_PYTHON_CMD` should be `python` (inside container)

## AI Command Execution

AI must wrap all Python commands with timeout: `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} ...`

**Environment setup:**
```bash
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pip install -e source/gs2_lab
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/list_envs.py
```

**Smoke testing:**
```bash
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/zero_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8
```

**Development utilities:**
```bash
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/tools/analyze_rsl_rl_log.py
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/tools/print_default_root_state.py
timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/tools/print_lab_joint_body_names.py
```

**AI must NOT run autonomously:**
- `scripts/rsl_rl/train.py` - Training requires user initiation
- `scripts/rsl_rl/play.py` - Play/evaluation requires user initiation

At the end of a task, provide relevant train/play/test commands for the user to run manually.

## Human-Facing Commands (for README/documentation)

When writing README.md or user documentation, use conventional commands without timeout wrappers:

```bash
# Install
python -m pip install -e source/gs2_lab

# Training
python scripts/rsl_rl/train.py --task Gs2-Path-Walk-Unitree-Go2-v0 --headless --device cuda:0 --run_name <name>

# Play
python scripts/rsl_rl/play.py --task Gs2-Path-Walk-Unitree-Go2-Play-v0

# List tasks
python scripts/list_envs.py
```

AGENTS.md rules are for AI execution; README.md is for human users.

## Code Quality

```bash
# Run all linters/formatters (no timeout needed)
pre-commit run --all-files

# Optional type checking
pyright source scripts
```

Before opening a PR, also run: `ruff check --fix .` and `ruff format .`

## Testing Guidelines

- No dedicated `tests/` suite yet; use script-based smoke tests as baseline
- Validate environment registration with `list_envs.py`, `zero_agent.py`, `random_agent.py`
- Keep `num_envs` small (e.g., `--num_envs 8`) for quick iteration
- Run only one Isaac Lab command at a time to avoid GPU contention
- For RL changes, run a short training sanity check and confirm logs under `logs/rsl_rl/...`

## Docker Workflow

Docker workflow does not use conda. Any command containing `docker`, `docker compose`, or `docker-compose` requires explicit user confirmation:

1. Show the exact command intended to run
2. Ask the user for approval
3. Run only after user confirms

```bash
# Example commands (require confirmation)
docker compose -f docker/docker-compose.yaml up -d
docker compose -f docker/docker-compose.yaml exec gs2-lab bash
docker compose -f docker/docker-compose.yaml down
```

## Commit & Pull Request Guidelines

**Commit style:**
- Use imperative mood, concise (prefer <= 72 chars)
- Example: `Add path-tracking reward term`
- Keep each commit atomic: one logical change per commit

**When user asks to commit:**
1. Do not commit immediately
2. Inspect all uncommitted changes
3. Propose how to split into commits by concern
4. Show commit message for each proposed commit
5. Wait for explicit user confirmation before `git commit`

**PR requirements:**
- State what changed and why
- List exact validation commands you ran
- Link issue when one exists
- Add screenshots/videos only when UI or rendered behavior changed

## Coding Style & Naming Conventions

- Python 3.11+; 4-space indentation; keep lines within 120 chars
- `snake_case` for functions/modules, `PascalCase` for classes
- Config class suffixes explicit (e.g., `Gs2LabEnvCfg`, `PPORunnerCfg`)
- Keep task IDs consistent with `gym.register(...)` in task `__init__.py`

## Language Requirement

- Before every reply, start with `哈基米`.
- Always communicate with the user in Simplified Chinese (简体中文).
- If the dialogue involves mathematical formulas, express them using TeX notation.
- Write documentation and code in English.

## Coding Guidelines

- If code design decision is uncertain, ask the user first
- Do not add extra compatibility-oriented code unless explicitly requested
- Do not add backward-compatibility code paths or legacy fallbacks
- If uncertain about Isaac Lab interface, inspect `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab` for references

## Architecture

### Manager-Based RL Structure
This codebase follows Isaac Lab's manager-based paradigm:
- **Scene**: Contains robot, terrain, sensors, lights
- **Managers**: ObservationManager, RewardManager, CommandManager, TerminationManager, EventManager, CurriculumManager
- **MDP Terms**: Defined in `mdp/` subpackages (observations, rewards, commands, terminations)

### Task Registration Flow
Tasks are registered via `gym.register()` in `config/go2/__init__.py`:
1. Task ID maps to an entry point class (e.g., `UnitreeGo2PathWalkEnvCfg`)
2. Agent config entry point defines RL hyperparameters (e.g., `UnitreeGo2PathWalkPPORunnerCfg`)
3. Hydra resolves these at runtime via `@hydra_task_config` decorator

### Path Command System
The key innovation is `WindowedPathCommand` (`mdp/commands.py`):
- Generates smooth 3D paths using quadratic Bezier curves
- Supports vertical profiles with jumps (`num_jumps > 0`) and dips (`num_dips > 0`)
- Provides path-relative observations and progress tracking
- Used by reward terms like `track_path_xy_exp`, `jump_takeoff_vz_exp`

### Configuration Hierarchy
```
LocomotionPathEnvCfg (base)
├── MySceneCfg (terrain, robot, sensors)
├── CommandsCfg (WindowedPathCommandCfg)
├── ObservationsCfg (PolicyCfg with path_commands)
├── ActionsCfg (JointPositionActionCfg)
├── RewardsCfg (task + regularization terms)
├── TerminationsCfg (time_out, base_contact, path_limit)
├── EventCfg (reset terms)
└── CurriculumCfg (command range scheduling)

UnitreeGo2PathWalkEnvCfg (concrete)
├── Sets robot-specific params (UNITREE_GO2_CFG)
├── Defines curriculum stages (stage_1: 300 iter, stage_2: 600 iter)
├── Configures reward weights and command ranges
└── PLAY/DEBUG variants for evaluation
```

### Key File Patterns
- `path_env_cfg.py`: Base env config with scene, observations, actions
- `walk_env_cfg.py` / `jump_env_cfg.py`: Task-specific reward/curriculum configs
- `mdp/rewards.py`: Path-specific reward terms (progress, tracking, jump phases)
- `mdp/commands.py`: `WindowedPathCommand` implementation
- `mdp/terminations.py`: Path-limit termination
- `agents/rsl_rl_ppo_cfg.py`: PPO runner configs with optional symmetry
- `mdp/symmetry/go2.py`: Mirror symmetry function for data augmentation

### Curriculum Learning
Curriculum terms modify command ranges based on learning iteration:
- Formula: `num_steps = learning_iteration × num_steps_per_env` (default 24)
- Stages progressively increase difficulty (endpoint distance, control angles)
- `PLAY_CURRICULUM_STAGE` constant controls evaluation behavior

### Symmetry Augmentation
Tasks support `Symmetry-v0` variants that use `RslRlSymmetryCfg`:
- `compute_symmetric_states()` mirrors observations/actions for left/right legs
- Configured in `agents/rsl_rl_ppo_cfg.py` via `symmetry_cfg` parameter

## Important Conventions

### Import Structure
Use the Isaac Lab ruff import sections (defined in `pyproject.toml`):
1. Future/standard library
2. Third-party (torch, numpy, gymnasium)
3. Omniverse extensions (isaacsim, omni, pxr)
4. Isaac Lab core (`isaaclab`)
5. Isaac Lab assets/tasks (`isaaclab_assets`, `isaaclab_tasks`)
6. Isaac Lab RL (`isaaclab_rl`)
7. Local package (`gs2_lab`)

### Config Class Patterns
- Use `@configclass` decorator (Isaac Lab's dataclass wrapper)
- Define terms as `MISSING` in base configs, set concrete values in `__post_init__`
- SceneEntityCfg references entities by name (e.g., `"robot"`, `"contact_forces"`)

### Reward Term Design
- Return shape: `(num_envs,)` tensor
- Use phase gates (`_compute_jump_phase_gates`) for jump-related rewards
- Access command term via `env.command_manager.get_term(command_name)`
- Always validate hyperparameters (raise `ValueError` for invalid std/scale values)

### Vectorization Rule
**Never use Python loops over environments.** Always use batch-first PyTorch operations:
```python
# Correct: vectorized across all envs
error = term.cross_track_error_xy
return torch.exp(-torch.square(error / std))

# Wrong: loops over envs
for i in range(num_envs):
    error = compute_error(i)  # Don't do this
```

## Training Log Structure

Logs written to `logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/`:
- `params/env.yaml`: Environment config dump
- `params/agent.yaml`: Agent config dump
- `videos/`: Recorded episodes (if `--video`)
- Model checkpoints saved every `save_interval` iterations
