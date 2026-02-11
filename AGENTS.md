# Repository Guidelines

## Project Structure & Module Organization
This repository is an Isaac Lab extension template.
- `source/gs2_lab/gs2_lab/`: main Python package (task registration, environment config, MDP logic, agent configs).
- `source/gs2_lab/config/extension.toml`: extension metadata.
- `source/gs2_lab/docs/`: project docs/changelog.
- `scripts/`: runnable utilities (`list_envs.py`, `zero_agent.py`, `random_agent.py`, `rsl_rl/train.py`, `rsl_rl/play.py`).
- `pyproject.toml` and `.pre-commit-config.yaml`: lint/format/type-check policy.

## Build, Test, and Development Commands
- Use conda env `lab232`
- `python -m pip install -e source/gs2_lab`: install package in editable mode.
- `python scripts/list_envs.py`: list registered gym tasks from this extension.
- `python scripts/zero_agent.py --task Gs2-Velocity-Flat-Unitree-Go2-v0`: smoke test with zero actions.
- `python scripts/random_agent.py --task Gs2-Velocity-Flat-Unitree-Go2-v0`: smoke test with random actions.
- `python scripts/rsl_rl/train.py --task Gs2-Velocity-Rough-Unitree-Go2-v0`: start PPO training run.
- Available task IDs:
  - `Gs2-Velocity-Flat-Unitree-Go2-v0`
  - `Gs2-Velocity-Flat-Unitree-Go2-Play-v0`
  - `Gs2-Velocity-Rough-Unitree-Go2-v0`
  - `Gs2-Velocity-Rough-Unitree-Go2-Play-v0`
- `pre-commit run --all-files`: run Ruff, formatting, codespell, and repo hygiene checks.
- `pyright source scripts`: optional static type check (configured with `typeCheckingMode = "off"` in this repo).

## Coding Style & Naming Conventions
- Python 3.10+; use 4-space indentation and keep lines within 120 chars.
- Run `ruff check --fix .` and `ruff format .` before opening a PR.
- Use `snake_case` for functions/modules, `PascalCase` for classes, and keep config class suffixes explicit (for example, `Gs2LabEnvCfg`, `PPORunnerCfg`).
- Keep task IDs and entry points consistent with `gym.register(...)` in task `__init__.py`.

## Testing Guidelines
- There is no dedicated `tests/` suite yet; use script-based smoke tests as the baseline.
- Validate environment registration and stepping with:
  `list_envs.py`, `zero_agent.py`, and `random_agent.py`.
- For RL changes, run a short training sanity check and confirm logs are written under `logs/rsl_rl/...`.
- If you add unit tests, place them under `tests/` and use `pytest`.

## Commit & Pull Request Guidelines
- Current history is minimal (`Initial commit`), so follow concise imperative commit subjects (for example, `Add cartpole reward term`).
- Keep commits focused by concern (env config, MDP reward logic, training script, tooling).
- PRs should clearly state what changed and why.
- PRs should list the exact validation commands you ran.
- PRs should link an issue when one exists.
- Add screenshots/videos only when UI or rendered behavior changed.

## Language Requirement
- Always talk to the user in Simplified Chinese (简体中文), and write doc, code in English.

## Coding Guidelines
- If you are uncertain about the interface of IsaacLab, please use the skill `collaborating-with-gemini-cli` to read the IsaacLab source code in `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab` and help you find useful information.
- You can also find many examples in the IsaacLab source code. 
- Never iterate over environments with Python loops (`for env_id in ...`) when computing per-env quantities. Always use PyTorch tensor-parallel operations (`batch-first` vectorization) for env-wise computation.
