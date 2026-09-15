#!/usr/bin/env python3
"""Train one cell of the 2x2 task-Q/Lyapunov event-mask experiment."""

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
ARCHIVE = ROOT / "core"
PHASE1 = ROOT / "research" / "experiments" / "phase1_multiseed"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ARCHIVE))
sys.path.insert(0, str(PHASE1))
sys.path.insert(0, str(HERE))

from env import Env  # noqa: E402
from factorized_mask_agent import FactorizedMaskHiLAC  # noqa: E402


VARIANTS = {
    "none": (False, False),
    "q_only": (True, False),
    "l_only": (False, True),
    "both": (True, True),
}


class EnvArgs:
    n_s = 30
    N_AUV = 2
    border_x = 200.0
    border_y = 200.0
    R_dc = 6.0
    episode_length = 500
    Q = 2.0
    alpha = 0.05
    enable_current = False


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def finite_mean(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else 0.0


def save_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--alpha3", type=float, default=0.1)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "research" / "data" / "reviewer_priority"
        / "mask_factorial" / "training",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    EnvArgs.episode_length = args.steps
    env = Env(EnvArgs())
    mask_task_q, mask_lyapunov = VARIANTS[args.variant]
    agents = [
        FactorizedMaskHiLAC(
            state_dim=env.state_dim,
            action_dim=2,
            alpha3=args.alpha3,
            lambda_init=0.05,
            lambda_lr=5e-5,
            lambda_max=5.0,
            lambda_warmup=5000,
            batch_size=256,
            buffer_size=100000,
            mask_task_q=mask_task_q,
            mask_lyapunov=mask_lyapunov,
        )
        for _ in range(EnvArgs.N_AUV)
    ]

    run_dir = args.output_root / args.variant / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["output_root"] = str(config["output_root"])
    config.update(
        {
            "mask_task_q": mask_task_q,
            "mask_lyapunov_target_and_drift": mask_lyapunov,
            "lambda_init": 0.05,
            "lambda_max": 5.0,
        }
    )
    save_json(run_dir / "config.json", config)
    history = []
    start = time.time()

    for episode in range(args.episodes):
        state = copy.deepcopy(env.reset())
        mode = [0] * EnvArgs.N_AUV
        hovers = [False] * EnvArgs.N_AUV
        hover_steps = np.zeros(EnvArgs.N_AUV, dtype=float)
        energy_j = np.zeros(EnvArgs.N_AUV, dtype=float)
        reward_total = 0.0
        uploads = np.zeros(EnvArgs.N_AUV, dtype=int)
        data_mb = np.zeros(EnvArgs.N_AUV, dtype=float)
        collisions = 0.0
        overflow_node_steps = 0.0
        constraints, satisfaction = [], []

        for step in range(args.steps):
            raw_actions = []
            for i in range(EnvArgs.N_AUV):
                if hovers[i]:
                    raw_actions.append(np.zeros(2, dtype=float))
                elif agents[i].total_steps < 1000:
                    raw_actions.append(np.random.uniform(-1.0, 1.0, size=2))
                else:
                    raw_actions.append(
                        agents[i].select_action(state[i], deterministic=False)
                    )
            env.posit_change(
                [np.asarray(a, dtype=float).copy() for a in raw_actions], hovers
            )
            next_state, rewards, done, data_rate, energy_w, crashes = env.step_move(
                hovers
            )
            reward_total += float(np.sum(rewards))
            collisions += float(np.sum(crashes))
            overflow_node_steps += float(env.N_DO)
            energy_j += np.asarray(energy_w, dtype=float)

            for i in range(EnvArgs.N_AUV):
                if mode[i] == 0:
                    distance = float(
                        np.linalg.norm(env.xy[i] - env.target_Pcenter[i])
                    )
                    other_distance = min(
                        float(np.linalg.norm(env.xy[i] - env.xy[j]))
                        for j in range(EnvArgs.N_AUV)
                        if j != i
                    )
                    event = bool(done[i])
                    agents[i].store_transition(
                        state[i],
                        raw_actions[i],
                        float(rewards[i]),
                        next_state[i],
                        event,
                        distance,
                        other_distance,
                        velocity=env.vxy[i].copy(),
                    )
                    state[i] = copy.deepcopy(next_state[i])
                    if event:
                        uploads[i] += 1
                        data_mb[i] += EnvArgs.Q * float(env.updata[i])
                        duration = EnvArgs.Q * float(env.updata[i]) / max(
                            float(data_rate[i]), 1e-6
                        )
                        mode[i] = max(1, int(math.ceil(duration)))
                        hovers[i] = True
                else:
                    mode[i] -= 1
                    hover_steps[i] += 1
                    if mode[i] == 0:
                        hovers[i] = False
                        state[i] = copy.deepcopy(
                            env.CHOOSE_AIM(idx=i, lamda=EnvArgs.alpha)
                        )

                if agents[i].total_steps >= 1000:
                    info = agents[i].train()
                    if info:
                        constraints.append(float(info["constraint_mean"]))
                        satisfaction.append(float(info["constraint_sat"]))
            env.Ft = step + 1

        total_uploads = int(uploads.sum())
        energy_kj = float(energy_j.sum() / 1000.0)
        denom = len(uploads) * float(np.square(uploads).sum())
        row = {
            "episode": episode,
            "reward": reward_total / 1000.0,
            "uploads": total_uploads,
            "uploads_by_auv": uploads.tolist(),
            "data_mb": float(data_mb.sum()),
            "jain_upload": float(np.square(uploads.sum()) / denom)
            if denom > 0
            else 0.0,
            "collision_steps": collisions,
            "overflow_ratio": overflow_node_steps / (args.steps * EnvArgs.n_s),
            "propulsion_energy_kj": energy_kj,
            "mean_propulsion_power_w": float(
                energy_j.sum() / (args.steps * EnvArgs.N_AUV)
            ),
            "energy_per_upload_kj": energy_kj / total_uploads
            if total_uploads
            else None,
            "data_efficiency_mb_per_kj": float(data_mb.sum()) / energy_kj
            if energy_kj
            else None,
            "constraint_mean": finite_mean(constraints),
            "constraint_satisfaction": finite_mean(satisfaction),
            "lambda": finite_mean([agent.lambda_value for agent in agents]),
            "elapsed_seconds": time.time() - start,
        }
        history.append(row)
        print(
            f"{args.variant} seed={args.seed} ep={episode:03d} "
            f"uploads={total_uploads:3d} overflow={row['overflow_ratio']:.3f} "
            f"energy={energy_kj:.1f}kJ lambda={row['lambda']:.3f}",
            flush=True,
        )
        if (episode + 1) % 10 == 0:
            save_json(
                run_dir / "training_history.json",
                {"config": config, "episodes": history},
            )
        if (episode + 1) % args.save_every == 0:
            for idx, agent in enumerate(agents):
                agent.save(str(run_dir / f"agent_{idx}_ep{episode + 1}.pt"))

    for idx, agent in enumerate(agents):
        agent.save(str(run_dir / f"final_agent_{idx}.pt"))
    save_json(
        run_dir / "training_history.json", {"config": config, "episodes": history}
    )


if __name__ == "__main__":
    main()
