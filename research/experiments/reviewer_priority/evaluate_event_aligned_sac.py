#!/usr/bin/env python3
"""Paired evaluation for Event-aligned SAC checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "core"
PHASE1 = ROOT / "research" / "experiments" / "phase1_multiseed"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(PHASE1))
sys.path.insert(0, str(HERE))

from env import Env  # noqa: E402
from evaluate_checkpoints import EnvArgs, evaluate_episode  # noqa: E402
from event_aligned_sac_agent import EventAlignedSAC  # noqa: E402


SEEDS = (101, 202, 303, 404, 505)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_agents(run_root: Path, seed: int, state_dim: int, checkpoint: int):
    agents = []
    for idx in range(EnvArgs.N_AUV):
        path = run_root / f"seed_{seed}" / f"agent_{idx}_ep{checkpoint}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        agent = EventAlignedSAC(state_dim=state_dim, action_dim=2)
        agent.load(str(path))
        agents.append(agent)
    return agents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--scenario-seed-base", type=int, default=9000)
    parser.add_argument("--checkpoint", type=int, default=400)
    parser.add_argument("--training-seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument(
        "--training-root",
        type=Path,
        default=ROOT / "research" / "data" / "reviewer_priority"
        / "event_aligned_sac" / "training",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "research" / "data" / "reviewer_priority"
        / "event_aligned_sac" / "paired_test",
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    seed_everything(0)
    probe = Env(EnvArgs())
    rows = []
    json_path = args.output_root / f"event_sac_ep{args.checkpoint}.json"
    csv_path = args.output_root / f"event_sac_ep{args.checkpoint}.csv"

    for training_seed in args.training_seeds:
        agents = load_agents(
            args.training_root, training_seed, probe.state_dim, args.checkpoint
        )
        for episode in range(args.episodes):
            scenario_seed = args.scenario_seed_base + episode
            row = evaluate_episode("Event-SAC", agents, scenario_seed, args.steps)
            row["training_seed"] = training_seed
            row.pop("reward", None)
            rows.append(row)
            print(
                f"Event-SAC train={training_seed} test={episode + 1:02d}/"
                f"{args.episodes}: uploads={row['uploads']:3d}, "
                f"overflow={row['overflow_ratio']:.4f}",
                flush=True,
            )
            json_path.write_text(
                json.dumps(
                    {
                        "protocol": {
                            **vars(args),
                            "training_root": str(args.training_root),
                            "output_root": str(args.output_root),
                        },
                        "episodes": rows,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
