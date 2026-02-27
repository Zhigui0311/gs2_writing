#!/usr/bin/env python3
"""Analyze RSL-RL TensorBoard event logs for fast AI-agent triage.

This script is primarily intended for AI agents and automation to quickly summarize
training trends from `events.out.tfevents.*` files.

If future AI-agent workflows require different summaries or outputs, agents may
modify this script based on concrete task needs.

For human inspection and deeper diagnosis, users are strongly recommended to use
visual tools such as TensorBoard.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

from tensorboard.backend.event_processing import event_accumulator


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return float("nan")
    return sum(values) / len(values)


def _format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.6g}"


def _find_event_file(target: Path) -> Path:
    if target.is_file():
        if target.name.startswith("events.out.tfevents."):
            return target
        raise FileNotFoundError(f"Not a TensorBoard event file: {target}")

    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")

    candidates = sorted(target.glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No event file found in directory: {target}")
    return candidates[-1]


def _series(ea: event_accumulator.EventAccumulator, tag: str) -> tuple[list[int], list[float]]:
    events = ea.Scalars(tag)
    return [event.step for event in events], [float(event.value) for event in events]


def _print_basic_stats(ea: event_accumulator.EventAccumulator, tag: str) -> None:
    steps, values = _series(ea, tag)
    if not values:
        return
    min_index = min(range(len(values)), key=values.__getitem__)
    max_index = max(range(len(values)), key=values.__getitem__)
    print(
        f"- {tag}: first={_format_float(values[0])}, last={_format_float(values[-1])}, "
        f"min={_format_float(values[min_index])}@{steps[min_index]}, "
        f"max={_format_float(values[max_index])}@{steps[max_index]}"
    )


def _print_window_delta(
    ea: event_accumulator.EventAccumulator,
    tag: str,
    head_window: int,
    tail_window: int,
) -> float:
    _, values = _series(ea, tag)
    if not values:
        return float("nan")
    head_mean = _mean(values[:head_window])
    tail_mean = _mean(values[-tail_window:])
    delta = tail_mean - head_mean
    print(
        f"- {tag}: head{head_window}={_format_float(head_mean)}, "
        f"tail{tail_window}={_format_float(tail_mean)}, delta={_format_float(delta)}"
    )
    return delta


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize RSL-RL TensorBoard log metrics.")
    parser.add_argument(
        "target",
        type=Path,
        help="Run directory containing `events.out.tfevents.*` or a direct event file path.",
    )
    parser.add_argument(
        "--head-window",
        type=int,
        default=100,
        help="Number of initial points for head mean (default: 100).",
    )
    parser.add_argument(
        "--tail-window",
        type=int,
        default=100,
        help="Number of final points for tail mean (default: 100).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Top-k reward terms by |delta| for compact ranking (default: 6).",
    )
    args = parser.parse_args()

    event_file = _find_event_file(args.target)
    ea = event_accumulator.EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    ea.Reload()

    scalar_tags = ea.Tags().get("scalars", [])
    print(f"Event file: {event_file}")
    print(f"Scalar tags: {len(scalar_tags)}")

    print("\n[Core Train Metrics]")
    for tag in ["Train/mean_reward", "Train/mean_episode_length", "Loss/value_function", "Policy/mean_noise_std"]:
        if tag in scalar_tags:
            _print_basic_stats(ea, tag)

    print("\n[Termination Rates]")
    for tag in sorted(t for t in scalar_tags if t.startswith("Episode_Termination/")):
        _print_window_delta(ea, tag, args.head_window, args.tail_window)

    print("\n[Path Metrics]")
    for tag in [
        "Metrics/base_path/cross_track_error_xy",
        "Metrics/base_path/height_error",
        "Metrics/base_path/progress",
    ]:
        if tag in scalar_tags:
            _print_window_delta(ea, tag, args.head_window, args.tail_window)

    print("\n[Reward Deltas]")
    reward_deltas: list[tuple[str, float]] = []
    for tag in sorted(t for t in scalar_tags if t.startswith("Episode_Reward/")):
        delta = _print_window_delta(ea, tag, args.head_window, args.tail_window)
        reward_deltas.append((tag, delta))

    ranked = sorted(reward_deltas, key=lambda item: abs(item[1]), reverse=True)
    print(f"\n[Top {args.top_k} Reward Changes By |delta|]")
    for tag, delta in ranked[: args.top_k]:
        print(f"- {tag}: delta={_format_float(delta)}")


if __name__ == "__main__":
    main()
