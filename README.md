# gs2_lab

Isaac Lab extension for manager-based locomotion tasks.

This README focuses on **Path Walk** workflow only.

## Environment Requirement

- OS/GPU setup that can run Isaac Lab + Isaac Sim.
- A Conda environment with Isaac Lab dependencies installed.
- For local runs (outside Docker), activate your environment before running commands:

```bash
conda activate <your_env_name>
```

- For Docker runs, conda is not used inside the container (`python` is used directly).

## Installation

1. Install Isaac Lab first (follow official Isaac Lab installation guide).
2. Clone this repository outside Isaac Lab source tree.
3. Install this extension in editable mode:

```bash
python -m pip install -e source/gs2_lab
```

## Docker Usage (Isaac Lab Image)

If you use the provided Docker workflow, the local source code will be mounted into the container,
and `gs2_lab` is installed in editable mode automatically at container startup.

Start container:

```bash
docker compose -f docker/docker-compose.yaml up -d
```

Enter container:

```bash
docker compose -f docker/docker-compose.yaml exec gs2-lab bash
```

Inside container, you can run Path Walk commands directly, for example:

```bash
python scripts/rsl_rl/train.py --task Gs2-Path-Walk-Unitree-Go2-v0
```

AI agent policy note for this repository:
- Any Docker operation must be confirmed by the user first.
- The AI should show the exact Docker command before asking for approval.

Stop / remove container:

```bash
docker compose -f docker/docker-compose.yaml stop
docker compose -f docker/docker-compose.yaml down
```

Recreate container after compose changes:

```bash
docker compose -f docker/docker-compose.yaml down
docker compose -f docker/docker-compose.yaml up -d
```

Cache and environment config:

- Base env file: `docker/.env.base`
- Default cache root: `docker/.cache`
- Optional custom cache root:

```bash
export DOCKER_CACHE_ROOT=/path/to/docker-cache
docker compose -f docker/docker-compose.yaml up -d
```

## Path Walk Task IDs

Primary task IDs used in this README:

- `Gs2-Path-Walk-Unitree-Go2-v0` (train)
- `Gs2-Path-Walk-Unitree-Go2-Play-v0` (play)

You can verify registration with:

```bash
python scripts/list_envs.py
```

## Quick Smoke Test (Optional)

Use dummy agents before RL training:

```bash
python scripts/zero_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8
python scripts/random_agent.py --task Gs2-Path-Walk-Unitree-Go2-v0 --num_envs 8
```

## Train (RSL-RL, Path Walk)

Minimal training command:

```bash
python scripts/rsl_rl/train.py --task Gs2-Path-Walk-Unitree-Go2-v0 --headless --device cuda:x agent.device=cuda:x --run_name <your_run_name>
```

or with symmetry augmentation:

```bash
python scripts/rsl_rl/train.py --task Gs2-Path-Walk-Unitree-Go2-Symmetry-v0 --headless --device cuda:x agent.device=cuda:x --run_name <your_run_name>
```


Training logs are written under:

- `logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/`

## Play (Use Latest Checkpoint)

After training, run play task:

```bash
python scripts/rsl_rl/play.py \
  --task Gs2-Path-Walk-Unitree-Go2-Play-v0
```

Specify an explicit checkpoint if needed:

```bash
python scripts/rsl_rl/play.py \
  --task Gs2-Path-Walk-Unitree-Go2-Play-v0 \
  --checkpoint /absolute/path/to/model.pt
```

Record a short play video:

```bash
python scripts/rsl_rl/play.py --task Gs2-Path-Walk-Unitree-Go2-Play-v0 --video --headless --checkpoint /absolute/path/to/model.pt
```

## Analyze Training Logs

```bash
python scripts/tools/analyze_rsl_rl_log.py
```

## Development Utilities

Print default root state:

```bash
python scripts/tools/print_default_root_state.py
```

Print joint/body names:

```bash
python scripts/tools/print_lab_joint_body_names.py
```

## Code Quality

```bash
pre-commit run --all-files
```

Optional:

```bash
pyright source scripts
```

## Notes

- Run only one Isaac Lab simulation/training command at a time to avoid GPU contention.
- For fast iteration, prefer smaller `--num_envs` and short `--max_iterations` first.
- Runtime policy details for AI (cache file, timeout, and command restrictions) are defined in `AGENTS.md`.
