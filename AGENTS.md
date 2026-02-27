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

## Runtime Configuration Cache (Required)
- Runtime config must be read from `.ai/gs2_runtime.env`.
- The cache file must store all of the following keys:
  - `GS2_RUNTIME_MODE` (`conda` or `docker`)
  - `GS2_CONDA_ENV`
  - `GS2_PYTHON_CMD`
- Initialization flow for AI:
  - Read `.ai/gs2_runtime.env` first.
  - If the file is missing, or any required key is missing, ask the user and write the file.
  - Use `GS2_PYTHON_CMD` from this cache as the only Python entrypoint.
- Value constraints:
  - If `GS2_RUNTIME_MODE=conda`, `GS2_CONDA_ENV` must be non-empty and `GS2_PYTHON_CMD` should be `conda run -n <env> python`.
  - If `GS2_RUNTIME_MODE=docker`, `GS2_PYTHON_CMD` should be `python` (inside container).
  - AI must not silently overwrite a user-provided `GS2_PYTHON_CMD`.

## README Writing Policy
- `AGENTS.md` command rules are for AI execution behavior.
- `README.md` is for human users, so keep user-facing commands simple and conventional.
- In README, keep local workflow written as:
  - activate conda env first (for example, `conda activate <your_env_name>`);
  - then run commands with plain `python ...`.
- Do not rewrite README commands to AI-only forms such as `${GS2_PYTHON_CMD}` or mandatory `timeout` wrappers unless the user explicitly requests it.

## Build, Test, and Development Commands
- Use `GS2_PYTHON_CMD` from `.ai/gs2_runtime.env` for all Python commands.
- For the complete and current task list, run `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/list_envs.py`.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} -m pip install -e source/gs2_lab`: install package in editable mode.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/zero_agent.py --task <TASK_ID>`: smoke test with zero actions.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/random_agent.py --task <TASK_ID>`: smoke test with random actions.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/tools/analyze_rsl_rl_log.py`: analyze RSL-RL training logs.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/tools/print_default_root_state.py`: print default root state.
- `timeout --signal=TERM --kill-after=10s 30s ${GS2_PYTHON_CMD} scripts/tools/print_lab_joint_body_names.py`: print joint/body names.
- `pre-commit run --all-files`: run Ruff, formatting, codespell, and repo hygiene checks.
- `pyright source scripts`: optional static type check (configured with `typeCheckingMode = "off"` in this repo).

## Coding Style & Naming Conventions
- Python 3.11+; use 4-space indentation and keep lines within 120 chars.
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
- AI must wrap all Python commands with `timeout --signal=TERM --kill-after=10s 30s`.
- AI must not run `scripts/rsl_rl/train.py` or `scripts/rsl_rl/play.py` autonomously.
- At the end of a task, AI should provide relevant Isaac Lab train/play/test commands for the user to run manually and verify results.

## Docker Permission Policy
- Docker workflow does not use conda.
- Any command containing `docker`, `docker compose`, or `docker-compose` requires explicit user confirmation before execution.
- Before running any Docker command, AI must:
  - show the exact command it intends to run;
  - ask the user for approval;
  - run only after the user confirms.

## Commit & Pull Request Guidelines
- Write commit subjects in imperative mood and keep them concise (prefer <= 72 chars), for example: `Add path-tracking reward term`.
- Keep each commit atomic: one logical change per commit, with related code/tests/docs grouped together so the commit can be reviewed and reverted independently.
- When the user asks to commit, do not commit immediately.
- First inspect all uncommitted changes and propose:
  - how to split changes into one or more commits by concern;
  - a commit message for each proposed commit.
- Show the proposal to the user and wait for explicit confirmation before executing any `git commit`.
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
- Unless explicitly requested by the user, do not add backward-compatibility code paths or legacy fallbacks.
- If you are uncertain about an Isaac Lab interface, use the `collaborating-with-gemini-cli` skill to inspect `/home/xiaobaige/isaaclab/v2.3.2/IsaacLab` and gather relevant references.
- You can also find many implementation examples directly in the Isaac Lab source tree.
- Never iterate over environments with Python loops (for example, `for env_id in ...`) when computing per-env quantities.
- Always use PyTorch tensor-parallel operations (batch-first vectorization) for per-environment computation.
