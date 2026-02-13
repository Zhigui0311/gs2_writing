# Repository Guidelines

## Project Structure & Module Organization
This repository is an Isaac Lab extension focused on manager-based locomotion tasks.
- `source/gs2_lab/gs2_lab/`: Main Python package (task registration, environment config, MDP logic, and agent configs).
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/velocity/`: velocity task implementation.
- `source/gs2_lab/gs2_lab/tasks/manager_based/locomotion/path/`: path task implementation.
- `source/gs2_lab/config/extension.toml`: extension metadata.
- `source/gs2_lab/docs/`: Project docs and changelog.
- `scripts/`: Runnable utilities (`list_envs.py`, `zero_agent.py`, `random_agent.py`, `rsl_rl/train.py`, `rsl_rl/play.py`, `tools/analyze_rsl_rl_log.py`, `tools/print_default_root_state.py`, `tools/print_lab_joint_body_names.py`).
- `pyproject.toml` and `.pre-commit-config.yaml`: Lint/format/type-check settings.

## Build, Test, and Development Commands
- Use conda env `lab232`.
- Hard requirement: all Python commands in this project (including AI debugging) must use `conda run -n lab232 python`; do not use system-default `python`.
- `python -m pip install -e source/gs2_lab`: install package in editable mode.
- `python scripts/list_envs.py`: list registered gym tasks from this extension.
- `python scripts/zero_agent.py --task <TASK_ID>`: smoke test with zero actions for any registered task.
- `python scripts/random_agent.py --task <TASK_ID>`: smoke test with random actions for any registered task.
- `python scripts/rsl_rl/train.py --task Gs2-Velocity-Rough-Unitree-Go2-v0`: start PPO training run.
- `python scripts/tools/analyze_rsl_rl_log.py`: analyze RSL-RL training logs.
- Example task IDs:
  - `Gs2-Velocity-Flat-Unitree-Go2-v0`
  - `Gs2-Velocity-Flat-Unitree-Go2-Play-v0`
  - `Gs2-Velocity-Rough-Unitree-Go2-v0`
  - `Gs2-Velocity-Rough-Unitree-Go2-Play-v0`
  - `Gs2-Path-Walk-Unitree-Go2-v0`
  - `Gs2-Path-Walk-Unitree-Go2-Play-v0`
  - `Gs2-Path-Walk-Unitree-Go2-Debug-v0`
  - `Gs2-Path-Jump-Unitree-Go2-v0`
  - `Gs2-Path-Jump-Unitree-Go2-Play-v0`
  - `Gs2-Path-Jump-Unitree-Go2-Debug-v0`
- For the complete and current task list, run `python scripts/list_envs.py`.
- `pre-commit run --all-files`: run Ruff, formatting, codespell, and repo hygiene checks.
- `pyright source scripts`: optional static type check (configured with `typeCheckingMode = "off"` in this repo).

## Coding Style & Naming Conventions
- Python 3.10+; use 4-space indentation and keep lines within 120 chars.
- Run `ruff check --fix .` and `ruff format .` before opening a PR.
- Use `snake_case` for functions/modules, `PascalCase` for classes, and keep config class suffixes explicit (for example, `Gs2LabEnvCfg`, `PPORunnerCfg`).
- Keep task IDs and entry points consistent with `gym.register(...)` in task `__init__.py`.

## Testing Guidelines
- There is no dedicated `tests/` suite yet; use script-based smoke tests as the baseline.
- Validate environment registration and stepping with `list_envs.py`, `zero_agent.py`, and `random_agent.py`.
- For Isaac Lab script-based validation, keep `num_envs` small (for example, `--num_envs 8`) for quick iteration.
- Run only one Isaac Lab command at a time to avoid GPU contention.
- For RL changes, run a short training sanity check and confirm logs are written under `logs/rsl_rl/...`.
- If you add unit tests, place them under `tests/` and use `pytest`.
- AI must not run Isaac Lab train/play/test/validation commands autonomously. At the end of a task, AI should provide relevant Isaac Lab test commands for the user to run manually and verify results.

## Commit & Pull Request Guidelines
- Current history is minimal (`Initial commit`), so follow concise imperative commit subjects (for example, `Add cartpole reward term`).
- Keep commits focused by concern (env config, MDP reward logic, training script, tooling).
- PRs should clearly state what changed and why.
- PRs should list the exact validation commands you ran.
- PRs should link an issue when one exists.
- Add screenshots/videos only when UI or rendered behavior changed.

## Language Requirement
- Before every reply, start with `哈基米`.
- Always communicate with the user in Simplified Chinese (简体中文).
- If the dialogue involves mathematical formulas, express them using TeX notation.
- Write documentation and code in English.

## Coding Guidelines
- If a code design decision is uncertain, ask the user first instead of making the decision unilaterally.
- Do not add extra compatibility-oriented code unless the user explicitly requests compatibility support.
- If you are uncertain about an Isaac Lab interface, use the `collaborating-with-gemini-cli` skill to inspect `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab` and gather relevant references.
- You can also find many implementation examples directly in the Isaac Lab source tree.
- Never iterate over environments with Python loops (for example, `for env_id in ...`) when computing per-env quantities.
- Always use PyTorch tensor-parallel operations (batch-first vectorization) for per-environment computation.
