#!/usr/bin/env python3
"""Evaluate one newly trained method/seed on the shared locked test scenarios."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CODE = ROOT / "core"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CODE))

from ddpg_agent import DDPGAgent  # noqa: E402
from env import Env  # noqa: E402
from evaluate_checkpoints import EnvArgs, evaluate_episode, seed_everything  # noqa: E402
from lyapunov_td3 import LyapunovSAC  # noqa: E402
from segment_aligned_agent import SegmentAlignedHiLAC  # noqa: E402


TRAINING = ROOT / "research" / "data" / "phase1_multiseed" / "training"
OUTPUT = ROOT / "research" / "data" / "phase1_multiseed" / "final_test"


def load_hilac(run_dir: Path, aligned: bool, state_dim: int):
    agents = []
    for idx in range(EnvArgs.N_AUV):
        agent = SegmentAlignedHiLAC(
            state_dim=state_dim, action_dim=2, alpha3=0.1, lambda_init=0.05,
            lambda_max=5.0, segment_aligned=aligned,
        )
        checkpoint = torch.load(run_dir / f"final_agent_{idx}.pt", map_location="cpu", weights_only=False)
        agent.actor.load_state_dict(checkpoint["actor"])
        agent.q_critic.load_state_dict(checkpoint["q_critic"])
        agent.lyap_critic.load_state_dict(checkpoint["lyap_critic"])
        agent.q_critic_target = copy.deepcopy(agent.q_critic)
        agent.lyap_target = copy.deepcopy(agent.lyap_critic)
        agent.lambda_value = float(checkpoint["lambda_value"])
        agent.update_count = int(checkpoint["update_count"])
        agents.append(agent)
    return agents


def load_agents(method: str, seed: int, state_dim: int):
    key = method.lower().replace("-", "_")
    run_dir = TRAINING / key / f"seed_{seed}"
    if method in {"SA-LAC", "LAC-Pure"}:
        return load_hilac(run_dir, method == "SA-LAC", state_dim)
    agents = []
    for idx in range(EnvArgs.N_AUV):
        if method == "SAC":
            agent = LyapunovSAC(state_dim=state_dim, action_dim=2, use_lyapunov=False,
                                use_adaptive_alpha3=False, batch_size=256, buffer_size=100000)
        else:
            agent = DDPGAgent(state_dim=state_dim, action_dim=2, hidden_dim=256,
                              discount=0.99, tau=0.005, lr=3e-4,
                              batch_size=256, buffer_size=100000)
        agent.load(str(run_dir) + "/", "final", idx=idx)
        agents.append(agent)
    return agents


def persist(method: str, seed: int, rows: list[dict], protocol: dict) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = f"{method.lower().replace('-', '_')}_seed_{seed}"
    json_path = OUTPUT / f"{stem}.json"
    csv_path = OUTPUT / f"{stem}.csv"
    json_path.write_text(json.dumps({"protocol": protocol, "episodes": rows}, indent=2), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["SA-LAC", "LAC-Pure", "SAC", "DDPG"], required=True)
    p.add_argument("--training-seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--test-seed-base", type=int, default=9000)
    args = p.parse_args()
    seed_everything(0)
    EnvArgs.episode_length = args.steps
    probe = Env(EnvArgs())
    agents = load_agents(args.method, args.training_seed, probe.state_dim)
    protocol = vars(args)
    rows = []
    for episode in range(args.episodes):
        scenario_seed = args.test_seed_base + episode
        row = evaluate_episode(args.method, agents, scenario_seed, args.steps)
        row["training_seed"] = args.training_seed
        rows.append(row)
        persist(args.method, args.training_seed, rows, protocol)
        print(f"{args.method} train-seed={args.training_seed} test={episode + 1:02d}/{args.episodes} "
              f"uploads={row['uploads']} Mb/kJ={row['data_efficiency_mb_per_kj']}", flush=True)


if __name__ == "__main__":
    main()
