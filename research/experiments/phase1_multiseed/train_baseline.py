#!/usr/bin/env python3
"""Unified Phase-1 training for SAC and a genuine DDPG baseline."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "core"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ddpg_agent import DDPGAgent  # noqa: E402
from env import Env  # noqa: E402
from lyapunov_td3 import LyapunovSAC  # noqa: E402


class EnvArgs:
    n_s, N_AUV = 30, 2
    border_x, border_y, R_dc = 200.0, 200.0, 6.0
    episode_length, Q, alpha = 500, 2.0, 0.05
    enable_current = False


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["SAC", "DDPG"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--output-root", type=Path, default=ROOT / "research" / "data" / "phase1_multiseed" / "training")
    args = p.parse_args()
    seed_everything(args.seed)
    EnvArgs.episode_length = args.steps
    env = Env(EnvArgs())
    if args.method == "SAC":
        agents = [LyapunovSAC(state_dim=env.state_dim, action_dim=2, use_lyapunov=False,
                              use_adaptive_alpha3=False, batch_size=256, buffer_size=100000)
                  for _ in range(EnvArgs.N_AUV)]
    else:
        agents = [DDPGAgent(state_dim=env.state_dim, action_dim=2, hidden_dim=256,
                            discount=0.99, tau=0.005, lr=3e-4, batch_size=256,
                            buffer_size=100000) for _ in range(EnvArgs.N_AUV)]
    run_dir = args.output_root / args.method.lower() / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "output_root": str(args.output_root), "ddpg_single_q": args.method == "DDPG"}
    save_json(run_dir / "config.json", config)
    history, start = [], time.time()

    for episode in range(args.episodes):
        state = copy.deepcopy(env.reset())
        mode, hovers = [0] * EnvArgs.N_AUV, [False] * EnvArgs.N_AUV
        uploads = np.zeros(EnvArgs.N_AUV, dtype=int)
        data_mb = np.zeros(EnvArgs.N_AUV)
        energy_j = np.zeros(EnvArgs.N_AUV)
        reward_total = collisions = overflow_node_steps = 0.0
        exploration = max(0.1, 0.8 * (0.99998 ** (episode * args.steps)))
        for step in range(args.steps):
            raw_actions = []
            for i, agent in enumerate(agents):
                if hovers[i]:
                    action = np.zeros(2)
                elif episode * args.steps + step < 1000:
                    action = np.random.uniform(-1, 1, 2)
                else:
                    action = agent.select_action(state[i], deterministic=False)
                    if args.method == "DDPG":
                        action = np.clip(action + exploration * np.random.randn(2), -1, 1)
                raw_actions.append(np.asarray(action))
            env.posit_change([a.copy() for a in raw_actions], hovers)
            next_state, rewards, done, rates, energy_w, crashes = env.step_move(hovers)
            reward_total += float(np.sum(rewards))
            collisions += float(np.sum(crashes))
            overflow_node_steps += float(env.N_DO)
            energy_j += np.asarray(energy_w)
            for i, agent in enumerate(agents):
                if mode[i] == 0:
                    agent.store_transition(state[i], raw_actions[i], float(rewards[i]), next_state[i], False)
                    state[i] = copy.deepcopy(next_state[i])
                    if done[i]:
                        uploads[i] += 1
                        data_mb[i] += EnvArgs.Q * float(env.updata[i])
                        duration = EnvArgs.Q * float(env.updata[i]) / max(float(rates[i]), 1e-6)
                        mode[i] = max(1, int(math.ceil(duration)))
                        hovers[i] = True
                else:
                    mode[i] -= 1
                    if mode[i] == 0:
                        hovers[i] = False
                        state[i] = copy.deepcopy(env.CHOOSE_AIM(idx=i, lamda=EnvArgs.alpha))
                if len(agent.replay_buffer) >= 256:
                    agent.train()
            env.Ft = step + 1
        total_uploads = int(uploads.sum())
        energy_kj = float(energy_j.sum() / 1000.0)
        denom = len(uploads) * float(np.square(uploads).sum())
        row = {
            "episode": episode, "reward": reward_total / 1000.0, "uploads": total_uploads,
            "uploads_by_auv": uploads.tolist(), "data_mb": float(data_mb.sum()),
            "jain_upload": float(np.square(uploads.sum()) / denom) if denom else 0.0,
            "collision_steps": collisions,
            "overflow_ratio": overflow_node_steps / (args.steps * EnvArgs.n_s),
            "propulsion_energy_kj": energy_kj,
            "mean_propulsion_power_w": float(energy_j.sum() / (args.steps * EnvArgs.N_AUV)),
            "energy_per_upload_kj": energy_kj / total_uploads if total_uploads else None,
            "data_efficiency_mb_per_kj": float(data_mb.sum()) / energy_kj if energy_kj else None,
            "elapsed_seconds": time.time() - start,
        }
        history.append(row)
        print(f"{args.method} seed={args.seed} ep={episode:03d} uploads={total_uploads:3d} "
              f"overflow={row['overflow_ratio']:.3f} energy={energy_kj:.1f}kJ", flush=True)
        if (episode + 1) % 10 == 0:
            save_json(run_dir / "training_history.json", {"config": config, "episodes": history})
        if (episode + 1) % args.save_every == 0:
            for i, agent in enumerate(agents):
                agent.save(str(run_dir) + "/", episode + 1, idx=i)
    for i, agent in enumerate(agents):
        agent.save(str(run_dir) + "/", "final", idx=i)
    save_json(run_dir / "training_history.json", {"config": config, "episodes": history})


if __name__ == "__main__":
    main()
