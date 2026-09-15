#!/usr/bin/env python3
"""Paired evaluation and theory diagnostics for 3--4 AUV scaling runs."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import sys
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


class EnvArgs:
    n_s = 30
    N_AUV = 3
    border_x = 200.0
    border_y = 200.0
    R_dc = 6.0
    episode_length = 500
    Q = 2.0
    alpha = 0.05
    enable_current = False


TRAINING = ROOT / "research" / "data" / "scaling_event" / "training"
OUTPUT = ROOT / "research" / "data" / "scaling_event" / "final_test"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def finite_mean(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else None


def quantile(values, q):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, q)) if arr.size else None


def load_agents(method: str, n_auv: int, seed: int, state_dim: int, training_root: Path = TRAINING):
    run_dir = training_root / f"nauv_{n_auv}" / method.lower().replace("-", "_") / f"seed_{seed}"
    agents = []
    for idx in range(n_auv):
        agent = SegmentAlignedHiLAC(
            state_dim=state_dim, action_dim=2, alpha3=0.1,
            lambda_init=0.05, lambda_max=5.0,
            segment_aligned=(method == "SA-LAC"),
        )
        agent.load(str(run_dir / f"final_agent_{idx}.pt"))
        agents.append(agent)
    return agents


def pairwise_distances(xy: np.ndarray) -> np.ndarray:
    return np.asarray(
        [np.linalg.norm(xy[i] - xy[j]) for i in range(len(xy)) for j in range(i + 1, len(xy))],
        dtype=float,
    )


def evaluate_episode(method: str, agents, n_auv: int, scenario_seed: int, steps: int, trace_path=None) -> dict:
    seed_everything(scenario_seed)
    EnvArgs.N_AUV = n_auv
    EnvArgs.episode_length = steps
    env = ScalableEnv(EnvArgs())
    state = copy.deepcopy(env.reset())
    trace = {'scenario_seed': scenario_seed, 'method': method, 'n_auv': n_auv,
             'devices': env.SoPcenter.tolist(), 'positions': [env.xy.tolist()],
             'usv': [env.usv_xy.tolist()], 'hover_at_step_start': [], 'entries': []}
    mode = [0] * n_auv
    hovers = [False] * n_auv
    arrivals = np.zeros(n_auv, dtype=int)
    data_mb = np.zeros(n_auv, dtype=float)
    energy_j = np.zeros(n_auv, dtype=float)
    segment_age = np.zeros(n_auv, dtype=int)
    arrival_distance = np.full(n_auv, np.nan)

    overflow_node_steps = collision_agent_steps = 0.0
    collision_episode = False
    min_separation = np.inf
    near_pair_samples: list[float] = []
    contractions: list[float] = []
    reset_jumps: list[float] = []
    segment_times: list[float] = []
    upload_durations: list[float] = []
    serviced_nodes: set[int] = set()
    boundary_q: list[float] = []
    boundary_l: list[float] = []
    drift_residuals: list[float] = []
    comparison_ratios: list[float] = []
    mixed_mode_steps = 0
    concurrent_upload_steps = 0
    active_auv_fractions: list[float] = []

    for step in range(steps):
        trace['hover_at_step_start'].append(list(hovers))
        n_hover = int(sum(hovers))
        mixed_mode_steps += int(0 < n_hover < n_auv)
        concurrent_upload_steps += int(n_hover >= 2)
        active_auv_fractions.append((n_auv - n_hover) / n_auv)
        old_target = env.target_Pcenter.copy()
        old_dist = np.linalg.norm(env.xy - old_target, axis=1)
        actions = [
            np.zeros(2, dtype=float) if hovers[i]
            else np.asarray(agents[i].select_action(state[i], deterministic=True), dtype=float)
            for i in range(n_auv)
        ]
        env.posit_change([a.copy() for a in actions], hovers)
        next_state, rewards, done, rates, power_w, crashes = env.step_move(hovers)
        trace['positions'].append(env.xy.tolist())
        trace['usv'].append(env.usv_xy.tolist())
        trace['entries'].append([bool(done[i]) and mode[i] == 0 for i in range(n_auv)])
        new_dist = np.linalg.norm(env.xy - old_target, axis=1)
        energy_j += np.asarray(power_w, dtype=float)
        overflow_node_steps += float(env.N_DO)
        collision_agent_steps += float(np.sum(crashes))
        collision_episode = collision_episode or bool(np.sum(crashes) > 0)
        pair_dist = pairwise_distances(env.xy)
        min_separation = min(min_separation, float(pair_dist.min()))
        near_pair_samples.extend((pair_dist < env.safe_dist).astype(float).tolist())

        for i, agent in enumerate(agents):
            if mode[i] == 0:
                segment_age[i] += 1
                if not done[i]:
                    contractions.append(float(new_dist[i] < old_dist[i]))

                neighbor_distance = min(
                    float(np.linalg.norm(env.xy[i] - env.xy[j])) for j in range(n_auv) if j != i
                )
                cost = agent.subtask_mgr.compute_subtask_cost(
                    state[i], actions[i],
                    agent.subtask_mgr.get_subtask(float(new_dist[i]), False),
                    float(new_dist[i]), neighbor_distance, env.vxy[i].copy(),
                )
                net_device = next(agent.actor.parameters()).device
                st = torch.as_tensor(state[i], dtype=torch.float32, device=net_device).unsqueeze(0)
                at = torch.as_tensor(actions[i], dtype=torch.float32, device=net_device).unsqueeze(0)
                nst = torch.as_tensor(next_state[i], dtype=torch.float32, device=net_device).unsqueeze(0)
                next_action = agent.select_action(next_state[i], deterministic=True)
                nat = torch.as_tensor(next_action, dtype=torch.float32, device=net_device).unsqueeze(0)
                with torch.no_grad():
                    current_l = float(agent.lyap_critic(st, at).item())
                    next_l = float(agent.lyap_critic(nst, nat).item())
                    q1, q2 = agent.q_critic(nst, nat)
                    next_q = float(torch.minimum(q1, q2).item())
                if new_dist[i] > 1e-3:
                    comparison_ratios.append(current_l / float(new_dist[i] ** 2))
                if done[i]:
                    boundary_q.append(abs(agent.gamma * next_q))
                    boundary_l.append(abs(agent.gamma * next_l))
                    serviced_nodes.add(int(env.idx_target[i]))
                    arrivals[i] += 1
                    data_mb[i] += EnvArgs.Q * float(env.updata[i])
                    segment_times.append(float(segment_age[i]))
                    segment_age[i] = 0
                    arrival_distance[i] = float(new_dist[i])
                    duration = EnvArgs.Q * float(env.updata[i]) / max(float(rates[i]), 1e-6)
                    upload_durations.append(float(duration))
                    mode[i] = max(1, int(math.ceil(duration)))
                    hovers[i] = True
                else:
                    drift_residuals.append(next_l - current_l + 0.1 * float(cost))
                state[i] = copy.deepcopy(next_state[i])
            else:
                mode[i] -= 1
                if mode[i] == 0:
                    hovers[i] = False
                    state[i] = copy.deepcopy(env.CHOOSE_AIM(idx=i, lamda=EnvArgs.alpha))
                    if np.isfinite(arrival_distance[i]):
                        reset_jumps.append(
                            float(np.linalg.norm(env.xy[i] - env.target_Pcenter[i]) - arrival_distance[i])
                        )
        env.Ft = step + 1

    total_uploads = int(arrivals.sum())
    energy_kj = float(energy_j.sum() / 1000.0)
    denom = n_auv * float(np.square(arrivals).sum())
    if trace_path is not None:
        trace['uploads_by_auv'] = arrivals.tolist()
        Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(trace_path).write_text(json.dumps(trace), encoding='utf-8')
    return {
        "method": method,
        "n_auv": n_auv,
        "scenario_seed": scenario_seed,
        "uploads": total_uploads,
        "uploads_per_auv": total_uploads / n_auv,
        "uploads_by_auv": arrivals.tolist(),
        "unique_devices_served": len(serviced_nodes),
        "data_mb": float(data_mb.sum()),
        "jain_upload": float(np.square(arrivals.sum()) / denom) if denom else 0.0,
        "overflow_ratio": overflow_node_steps / (steps * EnvArgs.n_s),
        "collision_agent_steps": collision_agent_steps,
        "collision_episode": float(collision_episode),
        "min_separation_m": min_separation,
        "near_pair_ratio": finite_mean(near_pair_samples),
        "propulsion_energy_kj": energy_kj,
        "mean_propulsion_power_w": float(energy_j.sum() / (steps * n_auv)),
        "data_efficiency_mb_per_kj": float(data_mb.sum()) / energy_kj if energy_kj else None,
        "event_rate_per_auv_step": total_uploads / (n_auv * steps),
        "asynchronous_mixed_mode_ratio": mixed_mode_steps / steps,
        "concurrent_upload_ratio": concurrent_upload_steps / steps,
        "mean_active_auv_fraction": finite_mean(active_auv_fractions),
        "segment_contraction_rate": finite_mean(contractions),
        "segment_time_mean_steps": finite_mean(segment_times),
        "reset_jump_mean_m": finite_mean(reset_jumps),
        "upload_duration_mean_steps": finite_mean(upload_durations),
        "boundary_continuation_q_mean": finite_mean(boundary_q),
        "boundary_continuation_l_mean": finite_mean(boundary_l),
        "drift_satisfaction": finite_mean([x <= 0 for x in drift_residuals]),
        "drift_residual_mean": finite_mean(drift_residuals),
        "drift_residual_p95": quantile(drift_residuals, 0.95),
        "empirical_L_over_e2_p05": quantile(comparison_ratios, 0.05),
        "empirical_L_over_e2_p50": quantile(comparison_ratios, 0.50),
        "empirical_L_over_e2_p95": quantile(comparison_ratios, 0.95),
    }


def persist(path_stem: Path, rows: list[dict], protocol: dict) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    path_stem.with_suffix(".json").write_text(
        json.dumps({"protocol": protocol, "episodes": rows}, indent=2), encoding="utf-8"
    )
    if rows:
        with path_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["SA-LAC", "LAC-Pure"], required=True)
    parser.add_argument("--n-auv", type=int, choices=[3, 4], required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--scenario-seed-base", type=int, default=15000)
    parser.add_argument("--training-root", type=Path, default=TRAINING)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)

    EnvArgs.N_AUV = args.n_auv
    probe = ScalableEnv(EnvArgs())
    agents = load_agents(
        args.method, args.n_auv, args.training_seed, probe.state_dim, args.training_root
    )
    stem = args.output_root / f"nauv_{args.n_auv}_{args.method.lower().replace('-', '_')}_seed_{args.training_seed}"
    if stem.with_suffix('.csv').exists():
        raise FileExistsError(f'Refusing to overwrite prior evaluation: {stem}')
    run_dir = args.training_root / f'nauv_{args.n_auv}' / args.method.lower().replace('-', '_') / f'seed_{args.training_seed}'
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run_dir.glob('final_agent_*.pt')}
    rows: list[dict] = []
    for test_idx in range(args.episodes):
        row = evaluate_episode(
            args.method, agents, args.n_auv, args.scenario_seed_base + test_idx, args.steps,
            trace_path=stem.parent / 'traces' / f'{stem.name}_scenario_{args.scenario_seed_base}.json'
            if args.training_seed == 101 and test_idx == 0 else None,
        )
        row["training_seed"] = args.training_seed
        rows.append(row)
        protocol = vars(args).copy()
        protocol["training_root"] = str(protocol["training_root"])
        protocol['output_root'] = str(protocol['output_root'])
        protocol['checkpoint_sha256'] = source_hashes
        protocol['evaluator_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        persist(stem, rows, protocol)
        print(
            f"N={args.n_auv} {args.method} train={args.training_seed} "
            f"test={test_idx + 1:02d}/{args.episodes} uploads={row['uploads']} "
            f"Jain={row['jain_upload']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
