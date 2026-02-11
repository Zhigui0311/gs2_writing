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
- `python scripts/zero_agent.py --task Template-Gs2-Lab-v0`: smoke test with zero actions.
- `python scripts/random_agent.py --task Template-Gs2-Lab-v0`: smoke test with random actions.
- `python scripts/rsl_rl/train.py --task Template-Gs2-Lab-v0`: start PPO training run.
- `scripts/kb_ctx.sh "<task description>"`: generate IsaacLab KB context at `/tmp/isaaclab_ctx.md` before coding.
- `scripts/kb_query.sh "<query>" [top_k]`: quick IsaacLab KB lookup without writing context file.
- `pre-commit run --all-files`: run Ruff, formatting, codespell, and repo hygiene checks.
- `pyright source scripts`: optional static type check (basic mode).

## Pre-Coding KB Workflow (Required for Code Changes)
- Before implementing any coding task or planning task, run `scripts/kb_ctx.sh "<task description>"`.
- Read `/tmp/isaaclab_ctx.md` and use it as implementation reference before editing project files.
- In your coding request text, include: `先阅读 /tmp/isaaclab_ctx.md，再在当前项目实现。`
- Default environment and retrieval policy are fixed:
  - conda env: `lab232`
  - `CONDA_NO_PLUGINS=true`
  - `conda run --no-capture-output` for real-time logs
  - retrieval: `hybrid` first, fallback to `lexical`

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
