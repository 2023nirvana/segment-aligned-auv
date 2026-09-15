#!/usr/bin/env python3
"""Paired Phase-1 checkpoint evaluation with task, energy, safety, and mechanism metrics.

This script is deliberately separate from archived training code. It only reads checkpoints
and writes a new JSON/CSV bundle under ``research/data/phase1_multiseed``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "core"
OUT = ROOT / "research" / "data" / "phase1_multiseed"
sys.path.insert(0, str(CODE))

from env import Env  # noqa: E402
from hilac_agent import HiLACAgent  # noqa: E402
from lyapunov_td3 import LyapunovSAC  # noqa: E402
from td3 import TD3  # noqa: E402


METHODS = {
    "SA-LAC": ("hilac", CODE / "models_phase1_hilac"),
    "LAC-Pure": ("lyapsac", CODE / "models_lyapsac_phase1_lac"),
    "SAC": ("sac", CODE / "models_lyapsac_phase1_sac"),
    "DDPG": ("td3", CODE / "models_ddpg_phase1_ddpg"),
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_agents(method: str, state_dim: int):
    kind, model_dir = METHODS[method]
    agents = []
    for idx in range(EnvArgs.N_AUV):
        if kind == "hilac":
            agent = HiLACAgent(state_dim=state_dim, action_dim=2, alpha3=0.03)
            # Local author-owned checkpoint; load explicitly because PyTorch 2.6
            # changed the default to weights_only=True.
            checkpoint = torch.load(
                model_dir / f"best_agent_{idx}.pt", map_location="cpu", weights_only=False
            )
            agent.actor.load_state_dict(checkpoint["actor"])
            agent.q_critic.load_state_dict(checkpoint["q_critic"])
            agent.lyap_critic.load_state_dict(checkpoint["lyap_critic"])
            agent.q_critic_target = copy.deepcopy(agent.q_critic)
            agent.lyap_target = copy.deepcopy(agent.lyap_critic)
            agent.lambda_value = float(checkpoint["lambda_value"])
            agent.update_count = int(checkpoint["update_count"])
        elif kind == "td3":
            agent = TD3(state_dim=state_dim, action_dim=2)
            agent.load(str(model_dir) + "/", "best", idx=idx)
        else:
            agent = LyapunovSAC(
                state_dim=state_dim,
                action_dim=2,
                use_lyapunov=(kind == "lyapsac"),
                use_adaptive_alpha3=False,
            )
            checkpoint = "best"
            if not (model_dir / f"LyapSAC_{idx}_best_actor.pth").exists():
                checkpoint = 500
            agent.load(str(model_dir) + "/", checkpoint, idx=idx)
        agents.append(agent)
    return agents


def jain(values) -> float:
    x = np.asarray(values, dtype=float)
    denom = len(x) * np.square(x).sum()
    return float(np.square(x.sum()) / denom) if denom > 0 else 0.0


def safe_ratio(num: float, den: float) -> float | None:
    return float(num / den) if den > 0 else None


def evaluate_episode(method: str, agents, scenario_seed: int, steps: int) -> dict:
    seed_everything(scenario_seed)
    EnvArgs.episode_length = steps
    env = Env(EnvArgs())
    state = copy.deepcopy(env.reset())

    n = EnvArgs.N_AUV
    mode = [0] * n
    hover_remaining = [0] * n
    hovers = [False] * n
    upload_counts = np.zeros(n, dtype=int)
    data_mb_by_auv = np.zeros(n, dtype=float)
    energy_j_by_auv = np.zeros(n, dtype=float)
    target_age = np.zeros(n, dtype=int)
    arrival_dist = np.full(n, np.nan)
    last_velocity = np.zeros((n, 2), dtype=float)

    reward_total = 0.0
    collision_steps = 0.0
    boundary_steps = 0.0
    overflow_node_steps = 0.0
    near_steps = 0
    separation_samples = []
    tracking_samples = []
    localization_samples = []
    buffer_mean_samples = []
    buffer_max_samples = []
    path_length_by_auv = np.zeros(n, dtype=float)
    hover_energy_j = np.zeros(n, dtype=float)
    upload_durations = []
    upload_rates = []
    serviced_nodes = set()
    contractions = []
    segment_times = []
    reset_jumps = []
    action_variations = []
    lyapunov_drifts = []
    lyapunov_satisfied = []
    boundary_continuation_l = []
    boundary_continuation_q = []
    lyapunov_delta = []
    lyapunov_cost = []
    alpha_satisfaction = {str(a): [] for a in (0.0, 0.03, 0.1, 0.3, 0.5, 1.0)}

    for step in range(steps):
        old_target = env.target_Pcenter.copy()
        old_dist = np.linalg.norm(env.xy - old_target, axis=1)
        actions = []
        for i in range(n):
            if hovers[i]:
                actions.append(np.zeros(2, dtype=float))
            else:
                actions.append(np.asarray(agents[i].select_action(state[i], deterministic=True), dtype=float))

        positions_before = env.xy.copy()
        env.posit_change([a.copy() for a in actions], hovers)
        actual_velocity = env.vxy.copy()
        actual_velocity[np.asarray(hovers, dtype=bool)] = 0.0
        action_variations.extend(np.linalg.norm(actual_velocity - last_velocity, axis=1).tolist())
        last_velocity = actual_velocity

        next_state, rewards, done, data_rate, energy_w, crashes = env.step_move(hovers)
        new_dist_same_target = np.linalg.norm(env.xy - old_target, axis=1)
        reward_total += float(np.sum(rewards))
        collision_steps += float(np.sum(crashes))
        boundary_steps += float(np.sum(env.FX))
        overflow_node_steps += float(env.N_DO)
        energy_j_by_auv += np.asarray(energy_w, dtype=float)  # 1 s simulation step
        hover_energy_j += np.asarray(energy_w, dtype=float) * np.asarray(hovers, dtype=float)
        path_length_by_auv += np.linalg.norm(env.xy - positions_before, axis=1)
        localization_samples.extend(np.linalg.norm(env.obs_xy - env.xy, axis=1).tolist())
        fill = np.asarray(env.b_S, dtype=float) / float(env.Fully_buffer)
        buffer_mean_samples.append(float(fill.mean()))
        buffer_max_samples.append(float(fill.max()))

        separation = float(np.linalg.norm(env.xy[0] - env.xy[1]))
        separation_samples.append(separation)
        near_steps += int(separation < env.safe_dist)

        for i in range(n):
            if mode[i] == 0:
                target_age[i] += 1
                tracking_samples.append(float(old_dist[i]))
                if not done[i]:
                    contractions.append(float(new_dist_same_target[i] < old_dist[i]))

                # Learned-critic diagnostics are meaningful only for the archived
                # SA-LAC implementation whose cost construction is known here.
                if method in {"SA-LAC", "LAC-Pure"} and hasattr(agents[i], "subtask_mgr"):
                    agent = agents[i]
                    neighbor_distance = min(
                        float(np.linalg.norm(env.xy[i] - env.xy[j])) for j in range(n) if j != i
                    )
                    subtask = agent.subtask_mgr.get_subtask(float(new_dist_same_target[i]), False)
                    cost = agent.subtask_mgr.compute_subtask_cost(
                        state[i], actions[i], subtask, float(new_dist_same_target[i]),
                        neighbor_distance, actual_velocity[i],
                    )
                    net_device = next(agent.actor.parameters()).device
                    state_t = torch.as_tensor(state[i], dtype=torch.float32, device=net_device).unsqueeze(0)
                    action_t = torch.as_tensor(actions[i], dtype=torch.float32, device=net_device).unsqueeze(0)
                    next_t = torch.as_tensor(next_state[i], dtype=torch.float32, device=net_device).unsqueeze(0)
                    next_action = agent.select_action(next_state[i], deterministic=True)
                    next_action_t = torch.as_tensor(next_action, dtype=torch.float32, device=net_device).unsqueeze(0)
                    with torch.no_grad():
                        current_l = float(agent.lyap_critic(state_t, action_t).item())
                        next_l = float(agent.lyap_critic(next_t, next_action_t).item())
                        q1, q2 = agent.q_critic(next_t, next_action_t)
                        next_q = float(torch.minimum(q1, q2).item())
                    if done[i]:
                        boundary_continuation_l.append(abs(agent.gamma * next_l))
                        boundary_continuation_q.append(abs(agent.gamma * next_q))
                    else:
                        delta_l = next_l - current_l
                        drift = delta_l + agent.alpha3 * float(cost)
                        lyapunov_delta.append(delta_l)
                        lyapunov_cost.append(float(cost))
                        for alpha_text, values in alpha_satisfaction.items():
                            values.append(float(delta_l + float(alpha_text) * float(cost) <= 0.0))
                        lyapunov_drifts.append(drift)
                        lyapunov_satisfied.append(float(drift <= 0.0))
                elif method == "Event-SAC" and hasattr(agents[i], "q_critic"):
                    # The task-boundary control has no Lyapunov module, but its
                    # hypothetical unmasked Q continuation is still directly
                    # comparable at the same communication events.
                    agent = agents[i]
                    net_device = next(agent.actor.parameters()).device
                    next_t = torch.as_tensor(
                        next_state[i], dtype=torch.float32, device=net_device
                    ).unsqueeze(0)
                    next_action = agent.select_action(next_state[i], deterministic=True)
                    next_action_t = torch.as_tensor(
                        next_action, dtype=torch.float32, device=net_device
                    ).unsqueeze(0)
                    with torch.no_grad():
                        q1, q2 = agent.q_critic(next_t, next_action_t)
                        next_q = float(torch.minimum(q1, q2).item())
                    if done[i]:
                        boundary_continuation_q.append(abs(agent.gamma * next_q))
                state[i] = copy.deepcopy(next_state[i])
                if done[i]:
                    serviced_nodes.add(int(env.idx_target[i]))
                    upload_counts[i] += 1
                    data_mb_by_auv[i] += EnvArgs.Q * float(env.updata[i])
                    segment_times.append(int(target_age[i]))
                    target_age[i] = 0
                    arrival_dist[i] = float(new_dist_same_target[i])
                    duration = EnvArgs.Q * float(env.updata[i]) / max(float(data_rate[i]), 1e-6)
                    upload_durations.append(float(duration))
                    upload_rates.append(float(data_rate[i]))
                    hover_remaining[i] = max(1, int(math.ceil(duration)))
                    mode[i] = hover_remaining[i]
                    hovers[i] = True
            else:
                mode[i] -= 1
                if mode[i] == 0:
                    hovers[i] = False
                    state[i] = copy.deepcopy(env.CHOOSE_AIM(idx=i, lamda=EnvArgs.alpha))
                    new_target_dist = float(np.linalg.norm(env.xy[i] - env.target_Pcenter[i]))
                    if np.isfinite(arrival_dist[i]):
                        reset_jumps.append(new_target_dist - float(arrival_dist[i]))

        env.Ft = step + 1

    energy_kj = float(energy_j_by_auv.sum() / 1000.0)
    uploads = int(upload_counts.sum())
    data_mb = float(data_mb_by_auv.sum())
    track = np.asarray(tracking_samples, dtype=float)
    sep = np.asarray(separation_samples, dtype=float)
    return {
        "method": method,
        "scenario_seed": scenario_seed,
        "steps": steps,
        "reward": reward_total / 1000.0,
        "uploads": uploads,
        "uploads_auv0": int(upload_counts[0]),
        "uploads_auv1": int(upload_counts[1]),
        "data_mb": data_mb,
        "jain_upload": jain(upload_counts),
        "overflow_ratio": overflow_node_steps / (steps * EnvArgs.n_s),
        "overflow_node_steps": overflow_node_steps,
        "collision_steps": collision_steps,
        "near_collision_ratio": near_steps / steps,
        "collision_episode": float(collision_steps > 0),
        "min_separation_m": float(sep.min()),
        "boundary_steps": boundary_steps,
        "boundary_episode": float(boundary_steps > 0),
        "propulsion_energy_kj": energy_kj,
        "mean_propulsion_power_w": float(energy_j_by_auv.sum() / (steps * n)),
        "energy_per_upload_kj": safe_ratio(energy_kj, uploads),
        "data_efficiency_mb_per_kj": safe_ratio(data_mb, energy_kj),
        "tracking_error_mean_m": float(track.mean()) if track.size else None,
        "tracking_error_p95_m": float(np.quantile(track, 0.95)) if track.size else None,
        "localization_error_mean_m": float(np.mean(localization_samples)),
        "localization_error_p95_m": float(np.quantile(localization_samples, 0.95)),
        "buffer_fill_mean": float(np.mean(buffer_mean_samples)),
        "buffer_fill_p95_max": float(np.quantile(buffer_max_samples, 0.95)),
        "path_length_total_m": float(path_length_by_auv.sum()),
        "hover_energy_fraction": safe_ratio(float(hover_energy_j.sum()), float(energy_j_by_auv.sum())),
        "upload_duration_mean_steps": float(np.mean(upload_durations)) if upload_durations else None,
        "upload_rate_mean_mbps": float(np.mean(upload_rates)) if upload_rates else None,
        "unique_nodes_serviced": len(serviced_nodes),
        "action_total_variation": float(np.mean(action_variations)),
        "segment_contraction_rate": float(np.mean(contractions)) if contractions else None,
        "segment_time_mean_steps": float(np.mean(segment_times)) if segment_times else None,
        "reset_jump_mean_m": float(np.mean(reset_jumps)) if reset_jumps else None,
        "lyapunov_drift_mean": float(np.mean(lyapunov_drifts)) if lyapunov_drifts else None,
        "lyapunov_constraint_satisfaction": float(np.mean(lyapunov_satisfied)) if lyapunov_satisfied else None,
        "boundary_continuation_l_mean": float(np.mean(boundary_continuation_l)) if boundary_continuation_l else None,
        "boundary_continuation_q_mean": float(np.mean(boundary_continuation_q)) if boundary_continuation_q else None,
        "lyapunov_delta_mean": float(np.mean(lyapunov_delta)) if lyapunov_delta else None,
        "lyapunov_cost_mean": float(np.mean(lyapunov_cost)) if lyapunov_cost else None,
        **{
            f"constraint_satisfaction_alpha_{alpha_text.replace('.', 'p')}":
                (float(np.mean(values)) if values else None)
            for alpha_text, values in alpha_satisfaction.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed-base", type=int, default=7000)
    parser.add_argument("--tag", default="archived_checkpoints_v1")
    args = parser.parse_args()

    unknown = sorted(set(args.methods) - set(METHODS))
    if unknown:
        raise SystemExit(f"Unknown methods: {unknown}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    json_path = OUT / f"{args.tag}.json"
    csv_path = OUT / f"{args.tag}.csv"
    for method in args.methods:
        seed_everything(0)
        probe_env = Env(EnvArgs())
        agents = load_agents(method, probe_env.state_dim)
        for episode in range(args.episodes):
            scenario_seed = args.seed_base + episode
            row = evaluate_episode(method, agents, scenario_seed, args.steps)
            rows.append(row)
            print(
                f"{method:9s} {episode + 1:02d}/{args.episodes}: "
                f"uploads={row['uploads']:3d}, energy={row['propulsion_energy_kj']:.1f} kJ, "
                f"overflow={row['overflow_ratio']:.3f}"
            )

            # Persist incrementally so a missing later checkpoint cannot discard
            # already completed paired scenarios.
            json_path.write_text(
                json.dumps({"protocol": vars(args), "episodes": rows}, indent=2),
                encoding="utf-8",
            )

    json_path.write_text(json.dumps({"protocol": vars(args), "episodes": rows}, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
