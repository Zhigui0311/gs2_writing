# Repository Guidelines

## Project Structure & Module Organization
This repository is an Isaac Lab extension focused on manager-based locomotion tasks.
- `source/gs2_lab/gs2_lab/`: main Python package (task registration, environment configs, MDP logic, agent configs).
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/`: path locomotion task implementation (`config/`, `mdp/`, `path_env_cfg.py`).
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/config/go2/`: Go2 task registration and env variants (`walk_env_cfg.py`, `jump_env_cfg.py`, and their `PLAY`/`DEBUG` configs).
- `source/gs2_lab/config/extension.toml`: extension metadata.
- `source/gs2_lab/docs/`: docs and changelog.
- `scripts/`: runnable utilities for env listing, smoke tests, RSL-RL train/play, and tools (`scripts/tools/*.py`).

## Build, Test, and Development Commands
Use conda env `lab232`.
- `python -m pip install -e source/gs2_lab`: editable install.
- `python scripts/list_envs.py`: list registered Gym tasks.
- `python scripts/zero_agent.py --task <TASK_ID>`: smoke test with zero actions for any registered task.
- `python scripts/random_agent.py --task <TASK_ID>`: smoke test with random actions for any registered task.
- `python scripts/rsl_rl/train.py --task Gs2-Velocity-Rough-Unitree-Go2-v0`: start PPO training.
- For path smoke tests, available path IDs include:
  - `Gs2-Path-Walk-Unitree-Go2-v0`
  - `Gs2-Path-Walk-Unitree-Go2-Play-v0`
  - `Gs2-Path-Walk-Unitree-Go2-Debug-v0`
  - `Gs2-Path-Jump-Unitree-Go2-v0`
  - `Gs2-Path-Jump-Unitree-Go2-Play-v0`
  - `Gs2-Path-Jump-Unitree-Go2-Debug-v0`
- `pre-commit run --all-files`: run Ruff, formatting, codespell, and repo hygiene checks.

## Coding Style & Naming Conventions
- Python 3.10+, 4-space indentation, max line length 120.
- Format/lint with `ruff check --fix .` and `ruff format .`.
- Use `snake_case` for functions/modules, `PascalCase` for classes.
- Keep config class names explicit (for example, `Gs2LabEnvCfg`, `PPORunnerCfg`).
- Keep task IDs aligned with `gym.register(...)` entries in each task `__init__.py`.

## Testing Guidelines
No dedicated `tests/` suite yet; use script-based validation.
- Run `list_envs.py`, then `zero_agent.py` and `random_agent.py`.
- Keep Isaac Lab checks small for iteration (for example, `--num_envs 8`).
- Run one Isaac Lab command at a time to avoid GPU contention.
- For RL changes, run a short training sanity check and confirm outputs under `logs/rsl_rl/...`.

## Commit & Pull Request Guidelines
- Follow concise imperative commit subjects (for example, `Add path-tracking reward term`).
- Keep commits scoped by concern (env config, MDP logic, scripts, tooling).
- PRs should include: what changed, why, exact validation commands, and linked issue (if any).
- Add screenshots/videos only when rendered behavior or UI outputs change.

## Agent-Specific Notes
- Write code and docs in English.
- Prefer tensor-parallel PyTorch operations for per-environment computations; avoid Python loops over environments.
- If an Isaac Lab API detail is unclear, inspect local Isaac Lab sources before implementing assumptions.
