# Repository Guidelines

## Project Structure & Module Organization
This repository is an Isaac Lab extension template for velocity locomotion tasks.
- `source/gs2_lab/gs2_lab/`: main Python package (task registration, environment configs, MDP logic, and agent configs).
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/velocity/config/go2/`: Go2 velocity task registration and env configs (`flat_env_cfg.py`, `rough_env_cfg.py`).
- `source/gs2_lab/config/extension.toml`: extension metadata.
- `source/gs2_lab/docs/`: documentation and changelog.
- `scripts/`: runnable utilities (`list_envs.py`, `zero_agent.py`, `random_agent.py`, `rsl_rl/train.py`, `rsl_rl/play.py`, `tools/analyze_rsl_rl_log.py`).
- `pyproject.toml`, `.pre-commit-config.yaml`: formatting, linting, and type-check settings.

## Runtime and Command Policy
- Follow root `AGENTS.md` for runtime cache and command rules.
- Read `GS2_PYTHON_CMD` from `.ai/gs2_runtime.env`.
- Wrap every Python command with:
  - `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} ...`
- Do not run `scripts/rsl_rl/train.py` or `scripts/rsl_rl/play.py` autonomously.

## Build, Test, and Development Commands
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pip install -e source/gs2_lab`: install extension in editable mode.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/list_envs.py`: verify task registration.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/zero_agent.py --task <TASK_ID>`: smoke test with zero actions for any registered task.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/random_agent.py --task <TASK_ID>`: smoke test with random actions for any registered task.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/rsl_rl/train.py --task <TASK_ID>`: user-run training command reference only.
- Velocity task IDs:
  - `Gs2-Velocity-Flat-Unitree-Go2-v0`
  - `Gs2-Velocity-Flat-Unitree-Go2-Play-v0`
  - `Gs2-Velocity-Rough-Unitree-Go2-v0`
  - `Gs2-Velocity-Rough-Unitree-Go2-Play-v0`
- `pre-commit run --all-files`: run Ruff, formatters, codespell, and hygiene checks.

## Coding Style & Naming Conventions
- Python 3.10+, 4-space indentation, max line length 120.
- Run `ruff check --fix .` and `ruff format .` before opening a PR.
- Naming: `snake_case` for functions/modules, `PascalCase` for classes.
- Keep config class suffixes explicit (for example, `Gs2LabEnvCfg`, `PPORunnerCfg`).
- Keep task IDs and entry points aligned with `gym.register(...)` in task `__init__.py`.

## Testing Guidelines
There is no dedicated `tests/` suite yet; use script-based validation.
- Run `list_envs.py`, `zero_agent.py`, and `random_agent.py` for registration and stepping checks.
- Keep `--num_envs` small (for example, `8`) for fast iteration.
- Run only one Isaac Lab command at a time to avoid GPU contention.
- For RL changes, run a short training pass and confirm logs under `logs/rsl_rl/...`.

## Commit & Pull Request Guidelines
- Use concise imperative commit subjects (for example, `Add terrain friction reward`).
- Keep commits scoped by concern (env config, MDP logic, training script, tooling).
- PRs should explain what changed and why, list exact validation commands, and link issues when available.
- Include screenshots/videos only when rendered behavior or UI output changes.
