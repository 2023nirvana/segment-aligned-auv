#!/usr/bin/env python3
"""Fresh, fixed-budget fleet study with validated full-state episode resume."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CODE = ROOT / "core"
PHASE1 = ROOT / "research" / "experiments" / "phase1_multiseed"
sys.path[:0] = [str(HERE), str(PHASE1), str(CODE)]

from scalable_env import ScalableEnv  # noqa: E402
from segment_aligned_agent import SegmentAlignedHiLAC  # noqa: E402
from reliable_checkpoint import load_full, save_full


class EnvArgs:
    n_s = 30
    N_AUV = 3
    border_x = 200.0
    border_y = 200.0
    R_dc = 6.0
    episode_length = 400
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
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else 0.0


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["SA-LAC", "LAC-Pure"], required=True)
    parser.add_argument("--n-auv", type=int, choices=[3, 4], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--stop-after", type=int, help="test-only interruption at an episode boundary")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume exclusively from the full-state checkpoint; never from weights only",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "research" / "data" / "fleet_r4_20260915" / "training",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert args.save_every > 0
    run_dir = args.output_root / f"nauv_{args.n_auv}" / args.method.lower().replace("-", "_") / f"seed_{args.seed}"
    if not args.resume and run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing run: {run_dir}")
    if args.resume and not (run_dir / 'full_state.pt').exists():
        raise FileNotFoundError('A complete full_state.pt is required; weights-only resume is prohibited')

    seed_everything(args.seed)
    EnvArgs.N_AUV = args.n_auv
    EnvArgs.episode_length = args.steps
    env = ScalableEnv(EnvArgs())
    aligned = args.method == "SA-LAC"
    agents = [
        SegmentAlignedHiLAC(
            state_dim=env.state_dim,
            action_dim=2,
            alpha3=0.1,
            lambda_init=0.05,
            lambda_lr=5e-5,
            lambda_max=5.0,
            lambda_warmup=5000,
            batch_size=256,
            buffer_size=100000,
            segment_aligned=aligned,
        )
        for _ in range(args.n_auv)
    ]

    method_key = args.method.lower().replace("-", "_")
    run_dir = args.output_root / f"nauv_{args.n_auv}" / method_key / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "output_root": str(args.output_root)}
    config.update(
        {
            "state_dim": env.state_dim,
            "R_dc": EnvArgs.R_dc,
            "n_devices": EnvArgs.n_s,
            "segment_aligned": aligned,
            "environment": "additive ScalableEnv; archived Phase-1 dynamics otherwise unchanged",
            "torch_version": torch.__version__,
            "checkpoint_protocol": "full objects, optimizer bindings, replay/PER, targets, RNG and environment",
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [Path(__file__), HERE / 'reliable_checkpoint.py', HERE / 'scalable_env.py',
                                        PHASE1 / 'segment_aligned_agent.py', CODE / 'hilac_agent.py',
                                        CODE / 'lac_core.py', CODE / 'env.py']},
        }
    )
    history: list[dict] = []
    start_episode = 0
    if args.resume:
        restored = load_full(run_dir / 'full_state.pt')
        for key in ['method', 'n_auv', 'seed', 'episodes', 'steps', 'source_sha256']:
            assert config[key] == restored['config'][key], f'Resume protocol mismatch: {key}'
        agents, env, history = restored['agents'], restored['env'], restored['history']
        start_episode = restored['next_episode']
        print(f'FULL-STATE resume at episode {start_episode}', flush=True)
    else:
        save_json(run_dir / "config.json", config)
    previous_elapsed = history[-1]['elapsed_seconds'] if history else 0.0
    start = time.time()

    for episode in range(start_episode, args.episodes):
        state = copy.deepcopy(env.reset())
        mode = [0] * args.n_auv
        hovers = [False] * args.n_auv
        uploads = np.zeros(args.n_auv, dtype=int)
        data_mb = np.zeros(args.n_auv, dtype=float)
        energy_j = np.zeros(args.n_auv, dtype=float)
        reward_total = collisions = overflow_node_steps = 0.0
        constraints: list[float] = []
        satisfaction: list[float] = []

        for step in range(args.steps):
            actions = []
            for i, agent in enumerate(agents):
                if hovers[i]:
                    action = np.zeros(2, dtype=float)
                elif agent.total_steps < 1000:
                    action = np.random.uniform(-1.0, 1.0, size=2)
                else:
                    action = agent.select_action(state[i], deterministic=False)
                actions.append(np.asarray(action, dtype=float))

            env.posit_change([a.copy() for a in actions], hovers)
            next_state, rewards, done, rates, power_w, crashes = env.step_move(hovers)
            reward_total += float(np.sum(rewards))
            collisions += float(np.sum(crashes))
            overflow_node_steps += float(env.N_DO)
            energy_j += np.asarray(power_w, dtype=float)

            for i, agent in enumerate(agents):
                if mode[i] == 0:
                    distance = float(np.linalg.norm(env.xy[i] - env.target_Pcenter[i]))
                    neighbor_distance = min(
                        float(np.linalg.norm(env.xy[i] - env.xy[j]))
                        for j in range(args.n_auv)
                        if j != i
                    )
                    segment_done = bool(done[i])
                    agent.store_transition(
                        state[i], actions[i], float(rewards[i]), next_state[i],
                        segment_done if aligned else False, distance, neighbor_distance,
                        velocity=env.vxy[i].copy(),
                    )
                    state[i] = copy.deepcopy(next_state[i])
                    if segment_done:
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

                if agent.total_steps >= 1000:
                    info = agent.train()
                    if info:
                        constraints.append(float(info["constraint_mean"]))
                        satisfaction.append(float(info["constraint_sat"]))
            env.Ft = step + 1

        total_uploads = int(uploads.sum())
        energy_kj = float(energy_j.sum() / 1000.0)
        denom = args.n_auv * float(np.square(uploads).sum())
        row = {
            "episode": episode,
            "reward": reward_total / 1000.0,
            "uploads": total_uploads,
            "uploads_per_auv": total_uploads / args.n_auv,
            "uploads_by_auv": uploads.tolist(),
            "data_mb": float(data_mb.sum()),
            "jain_upload": float(np.square(uploads.sum()) / denom) if denom else 0.0,
            "collision_agent_steps": collisions,
            "overflow_ratio": overflow_node_steps / (args.steps * EnvArgs.n_s),
            "propulsion_energy_kj": energy_kj,
            "mean_propulsion_power_w": float(energy_j.sum() / (args.steps * args.n_auv)),
            "data_efficiency_mb_per_kj": float(data_mb.sum()) / energy_kj if energy_kj else None,
            "constraint_mean": finite_mean(constraints),
            "constraint_satisfaction": finite_mean(satisfaction),
            "lambda": finite_mean([agent.lambda_value for agent in agents]),
            "elapsed_seconds": previous_elapsed + time.time() - start,
        }
        history.append(row)
        print(
            f"N={args.n_auv} {args.method} seed={args.seed} ep={episode:03d} "
            f"uploads={total_uploads:3d} perAUV={row['uploads_per_auv']:.2f} "
            f"overflow={row['overflow_ratio']:.3f} lambda={row['lambda']:.3f}",
            flush=True,
        )
        save_json(run_dir / "training_history.json", {"config": config, "episodes": history})
        if (episode + 1) % args.save_every == 0 or episode + 1 == args.episodes or episode + 1 == args.stop_after:
            save_full(run_dir / 'full_state.pt', agents, env, history, config)
        if (episode + 1) % 100 == 0:
            for i, agent in enumerate(agents):
                agent.save(str(run_dir / f"agent_{i}_ep{episode + 1}.pt"))
        if episode + 1 == args.stop_after and episode + 1 < args.episodes:
            print('Requested test interruption; full state saved.', flush=True)
            return

    for i, agent in enumerate(agents):
        agent.save(str(run_dir / f"final_agent_{i}.pt"))
    save_json(run_dir / "training_history.json", {"config": config, "episodes": history})


if __name__ == "__main__":
    main()
