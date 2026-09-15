#!/usr/bin/env python3
"""Paired evaluation of the 2x2 mask and post-upload SMDP checkpoints."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "core"
PHASE1_EXP = ROOT / "research" / "experiments" / "phase1_multiseed"
OUT = ROOT / "research" / "data" / "reviewer_priority" / "paired_test"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(PHASE1_EXP))

from env import Env  # noqa: E402
from evaluate_checkpoints import EnvArgs, evaluate_episode  # noqa: E402
from hilac_agent import HiLACAgent  # noqa: E402


SEEDS = (101, 202, 303, 404, 505)
RUNS = {
    "None": ROOT / "research" / "data" / "phase1_multiseed"
    / "training" / "lac_pure",
    "Q-only": ROOT / "research" / "data" / "reviewer_priority"
    / "mask_factorial" / "training" / "q_only",
    "L-only": ROOT / "research" / "data" / "reviewer_priority"
    / "mask_factorial" / "training" / "l_only",
    "Both (SA-LAC)": ROOT / "research" / "data" / "phase1_multiseed"
    / "training" / "sa_lac",
    "SMDP-LAC": ROOT / "research" / "data" / "reviewer_priority"
    / "smdp_continuation" / "training" / "smdp_all",
    "SMDP-Q + segment-L": ROOT / "research" / "data"
    / "reviewer_priority" / "smdp_continuation" / "training"
    / "smdp_q_segment_l",
    "Matched post-upload": ROOT / "research" / "data"
    / "reviewer_priority" / "matched_post_upload_ep400" / "training"
    / "matched_post_upload",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_agents(run_root: Path, seed: int, state_dim: int, checkpoint: str):
    agents = []
    run_dir = run_root / f"seed_{seed}"
    for idx in range(EnvArgs.N_AUV):
        filename = (
            f"final_agent_{idx}.pt"
            if checkpoint == "final"
            else f"agent_{idx}_ep{int(checkpoint)}.pt"
        )
        path = run_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        agent = HiLACAgent(state_dim=state_dim, action_dim=2, alpha3=0.1)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        agent.actor.load_state_dict(payload["actor"])
        agent.q_critic.load_state_dict(payload["q_critic"])
        agent.lyap_critic.load_state_dict(payload["lyap_critic"])
        agent.q_critic_target = copy.deepcopy(agent.q_critic)
        agent.lyap_target = copy.deepcopy(agent.lyap_critic)
        agent.lambda_value = float(payload["lambda_value"])
        agent.update_count = int(payload["update_count"])
        agents.append(agent)
    return agents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--scenario-seed-base", type=int, default=9000)
    parser.add_argument("--methods", nargs="+", choices=tuple(RUNS), default=list(RUNS))
    parser.add_argument("--tag", default="reviewer_priority_final")
    parser.add_argument(
        "--training-seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS)
    )
    parser.add_argument(
        "--checkpoint",
        default="final",
        help="'final' or a common episode number such as 400",
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    json_path = OUT / f"{args.tag}.json"
    csv_path = OUT / f"{args.tag}.csv"
    rows = []
    seed_everything(0)
    probe = Env(EnvArgs())

    for method in args.methods:
        for training_seed in args.training_seeds:
            agents = load_agents(
                RUNS[method], training_seed, probe.state_dim, args.checkpoint
            )
            for episode in range(args.episodes):
                scenario_seed = args.scenario_seed_base + episode
                # Passing SA-LAC enables implementation-compatible critic
                # diagnostics in the shared evaluator. Relabel immediately.
                row = evaluate_episode("SA-LAC", agents, scenario_seed, args.steps)
                row["method"] = method
                row["training_seed"] = training_seed
                # The archived environment repeats its +15 service bonus while
                # hovering. Task/energy/queue metrics are valid, but raw reward
                # is deliberately excluded from this comparison.
                row.pop("reward", None)
                rows.append(row)
                print(
                    f"{method:<22} train={training_seed} test={episode + 1:02d}/"
                    f"{args.episodes}: uploads={row['uploads']:3d}, "
                    f"overflow={row['overflow_ratio']:.4f}",
                    flush=True,
                )
                json_path.write_text(
                    json.dumps(
                        {
                            "protocol": vars(args),
                            "reward_note": "Raw reward excluded because archived hover steps repeat the service bonus.",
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
