#!/usr/bin/env python3
"""Collect held-out event and Lyapunov diagnostics for the Phase-1 paper.

The outputs are descriptive checks of theorem assumptions, not proofs.  They
use the episode-400 SA-LAC checkpoints and the same paired scenario seeds as
the factorial study.  Raw hover reward is corrected for the archived
environment's repeated +15 service bonus.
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
sys.path.insert(0, str(CODE))

from env import Env  # noqa: E402
from hilac_agent import HiLACAgent  # noqa: E402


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


def load_agents(root: Path, seed: int, state_dim: int, checkpoint: int):
    agents = []
    for idx in range(EnvArgs.N_AUV):
        path = root / f"seed_{seed}" / f"agent_{idx}_ep{checkpoint}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        agent = HiLACAgent(state_dim=state_dim, action_dim=2, alpha3=0.1)
        agent.actor.load_state_dict(payload["actor"])
        agent.q_critic.load_state_dict(payload["q_critic"])
        agent.lyap_critic.load_state_dict(payload["lyap_critic"])
        agent.q_critic_target = copy.deepcopy(agent.q_critic)
        agent.lyap_target = copy.deepcopy(agent.lyap_critic)
        agent.lambda_value = float(payload["lambda_value"])
        agent.update_count = int(payload["update_count"])
        agents.append(agent)
    return agents


def critic_values(agent, state, action, next_state):
    net_device = next(agent.actor.parameters()).device
    state_t = torch.as_tensor(state, dtype=torch.float32, device=net_device).unsqueeze(0)
    action_t = torch.as_tensor(action, dtype=torch.float32, device=net_device).unsqueeze(0)
    next_t = torch.as_tensor(next_state, dtype=torch.float32, device=net_device).unsqueeze(0)
    next_action = agent.select_action(next_state, deterministic=True)
    next_action_t = torch.as_tensor(
        next_action, dtype=torch.float32, device=net_device
    ).unsqueeze(0)
    with torch.no_grad():
        current_l = float(agent.lyap_critic(state_t, action_t).item())
        next_l = float(agent.lyap_critic(next_t, next_action_t).item())
        q1, q2 = agent.q_critic(next_t, next_action_t)
        next_q = float(torch.minimum(q1, q2).item())
    return current_l, next_l, next_q


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def q(values, level, default=None):
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return float(np.quantile(array, level)) if array.size else default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--scenario-seed-base", type=int, default=9000)
    parser.add_argument("--checkpoint", type=int, default=400)
    parser.add_argument("--training-seeds", nargs="+", type=int, default=[101,202,303,404,505])
    parser.add_argument(
        "--training-root",
        type=Path,
        default=ROOT / "research" / "data" / "phase1_multiseed"
        / "training" / "sa_lac",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "research" / "data" / "reviewer_priority"
        / "theory_diagnostics",
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    probe = Env(EnvArgs())
    nonarrival, events = [], []

    for training_seed in args.training_seeds:
        agents = load_agents(args.training_root, training_seed, probe.state_dim, args.checkpoint)
        for episode in range(args.episodes):
            scenario_seed = args.scenario_seed_base + episode
            seed_everything(scenario_seed)
            env = Env(EnvArgs())
            state = copy.deepcopy(env.reset())
            mode = [0] * EnvArgs.N_AUV
            hovers = [False] * EnvArgs.N_AUV
            segment_steps = [0] * EnvArgs.N_AUV
            segment_start_distance = np.linalg.norm(
                env.xy - env.target_Pcenter, axis=1
            ).astype(float).tolist()
            pending = [None] * EnvArgs.N_AUV

            for step in range(args.steps):
                old_targets = env.target_Pcenter.copy()
                old_distances = np.linalg.norm(env.xy - old_targets, axis=1)
                actions = [
                    np.zeros(2, dtype=float)
                    if hovers[i]
                    else np.asarray(
                        agents[i].select_action(state[i], deterministic=True),
                        dtype=float,
                    )
                    for i in range(EnvArgs.N_AUV)
                ]
                env.posit_change([action.copy() for action in actions], hovers)
                next_state, rewards, done, rates, _, _ = env.step_move(hovers)
                new_distances = np.linalg.norm(env.xy - old_targets, axis=1)

                for i, agent in enumerate(agents):
                    if mode[i] == 0:
                        segment_steps[i] += 1
                        current_l, next_l, next_q = critic_values(
                            agent, state[i], actions[i], next_state[i]
                        )
                        neighbor_distance = min(
                            float(np.linalg.norm(env.xy[i] - env.xy[j]))
                            for j in range(EnvArgs.N_AUV) if j != i
                        )
                        subtask = agent.subtask_mgr.get_subtask(
                            float(new_distances[i]), False
                        )
                        cost = float(agent.subtask_mgr.compute_subtask_cost(
                            state[i], actions[i], subtask, float(new_distances[i]),
                            neighbor_distance, env.vxy[i].copy()
                        ))
                        if not bool(done[i]):
                            drift = next_l - current_l + agent.alpha3 * cost
                            nonarrival.append({
                                "training_seed": training_seed,
                                "scenario_seed": scenario_seed,
                                "auv": i,
                                "step": step,
                                "segment_step": segment_steps[i],
                                "distance_m": float(old_distances[i]),
                                "next_distance_m": float(new_distances[i]),
                                "L": current_l,
                                "L_next": next_l,
                                "cost": cost,
                                "comparison_ratio": current_l / max(float(old_distances[i] ** 2), 1e-9),
                                "drift_residual": drift,
                                "distance_contracts": float(new_distances[i] < old_distances[i]),
                            })
                        else:
                            uploaded = EnvArgs.Q * float(env.updata[i])
                            duration = uploaded / max(float(rates[i]), 1e-6)
                            hover_steps = max(1, int(math.ceil(duration)))
                            pending[i] = {
                                "training_seed": training_seed,
                                "scenario_seed": scenario_seed,
                                "auv": i,
                                "arrival_step": step,
                                "old_target_x": float(old_targets[i, 0]),
                                "old_target_y": float(old_targets[i, 1]),
                                "arrival_x": float(env.xy[i, 0]),
                                "arrival_y": float(env.xy[i, 1]),
                                "old_error_m": float(new_distances[i]),
                                "segment_steps": segment_steps[i],
                                "segment_start_distance_m": float(segment_start_distance[i]),
                                "upload_duration_continuous": float(duration),
                                "upload_steps": hover_steps,
                                "entry_Q": next_q,
                                "entry_L": next_l,
                                "boundary_Q_contamination": agent.gamma * next_q,
                                "boundary_L_contamination": agent.gamma * next_l,
                                "segment_start_Q_contamination": (agent.gamma ** segment_steps[i]) * next_q,
                                "discounted_hover_reward": 0.0,
                                "hover_index": 0,
                            }
                            mode[i] = hover_steps
                            hovers[i] = True
                        state[i] = copy.deepcopy(next_state[i])
                    else:
                        item = pending[i]
                        item["hover_index"] += 1
                        hover_reward = float(rewards[i]) - (15.0 if bool(done[i]) else 0.0)
                        item["discounted_hover_reward"] += (
                            agents[i].gamma ** item["hover_index"]
                        ) * hover_reward
                        mode[i] -= 1
                        if mode[i] == 0:
                            hovers[i] = False
                            post_state = copy.deepcopy(
                                env.CHOOSE_AIM(idx=i, lamda=EnvArgs.alpha)
                            )
                            new_target = env.target_Pcenter[i].copy()
                            target_gap = float(np.linalg.norm(
                                new_target - np.array([
                                    item["old_target_x"], item["old_target_y"]
                                ])
                            ))
                            new_error = float(np.linalg.norm(env.xy[i] - new_target))
                            _, post_l, post_q = critic_values(
                                agents[i], post_state, np.zeros(2), post_state
                            )
                            h = int(item["upload_steps"])
                            item.update({
                                "new_target_x": float(new_target[0]),
                                "new_target_y": float(new_target[1]),
                                "target_gap_m": target_gap,
                                "new_error_m": new_error,
                                "reset_jump_m": new_error - item["old_error_m"],
                                "lower_bound_new_error_m": max(target_gap - EnvArgs.R_dc, 0.0),
                                "squared_reset": new_error**2 - item["old_error_m"]**2,
                                "squared_reset_lower_bound": target_gap * (target_gap - 2.0 * EnvArgs.R_dc),
                                "post_Q": post_q,
                                "post_L": post_l,
                                "duration_discount": agents[i].gamma ** (h + 1),
                                "valid_Q_continuation": item["discounted_hover_reward"] + (agents[i].gamma ** (h + 1)) * post_q,
                                "entry_minus_valid_Q": agents[i].gamma * item["entry_Q"] - item["discounted_hover_reward"] - (agents[i].gamma ** (h + 1)) * post_q,
                            })
                            events.append(item)
                            pending[i] = None
                            state[i] = post_state
                            segment_steps[i] = 0
                            segment_start_distance[i] = new_error
                env.Ft = step + 1
            print(
                f"seed={training_seed} scenario={scenario_seed}: "
                f"events={sum(r['training_seed']==training_seed and r['scenario_seed']==scenario_seed for r in events)}",
                flush=True,
            )

    write_csv(args.output_root / "nonarrival_records.csv", nonarrival)
    write_csv(args.output_root / "event_records.csv", events)
    summaries = []
    for seed in args.training_seeds:
        nr = [row for row in nonarrival if row["training_seed"] == seed]
        ev = [row for row in events if row["training_seed"] == seed]
        ratios = [row["comparison_ratio"] for row in nr]
        residuals = [row["drift_residual"] for row in nr]
        m1, m2 = q(ratios, 0.05), q(ratios, 0.95)
        epsilon95 = max(0.0, q(residuals, 0.95, 0.0))
        # The stored cost uses the post-motion distance, hence
        # c_t >= m_c ||e_{t+1}||^2 and rho=(1+eta*m_c/m2)^(-1).
        rho = 1.0 / (1.0 + 0.1e-4 / m2) if m2 and m2 > 0 else None
        n_med = int(round(q([row["segment_steps"] for row in ev], 0.5, 0)))
        e0_sq = q([row["segment_start_distance_m"] ** 2 for row in ev], 0.5, 0.0)
        empirical_bound_m = None
        if m1 and m2 and rho is not None and 0.0 < rho < 1.0:
            bound_sq = ((m2 / m1) * (rho**n_med) * e0_sq
                        + rho * epsilon95 / (m1 * (1.0 - rho)))
            empirical_bound_m = float(math.sqrt(max(bound_sq, 0.0)))
        summaries.append({
            "training_seed": seed,
            "nonarrival_samples": len(nr),
            "events": len(ev),
            "comparison_ratio_q05": m1,
            "comparison_ratio_median": q(ratios, 0.5),
            "comparison_ratio_q95": m2,
            "drift_residual_mean": float(np.mean(residuals)) if residuals else None,
            "drift_residual_q95": q(residuals, 0.95),
            "drift_satisfaction": float(np.mean(np.asarray(residuals) <= 0.0)) if residuals else None,
            "distance_contraction": float(np.mean([row["distance_contracts"] for row in nr])) if nr else None,
            "target_gap_mean_m": float(np.mean([row["target_gap_m"] for row in ev])) if ev else None,
            "reset_jump_mean_m": float(np.mean([row["reset_jump_m"] for row in ev])) if ev else None,
            "reset_lower_bound_holds": float(np.mean([row["new_error_m"] + 1e-8 >= row["lower_bound_new_error_m"] for row in ev])) if ev else None,
            "squared_reset_bound_holds": float(np.mean([row["squared_reset"] + 1e-8 >= row["squared_reset_lower_bound"] for row in ev])) if ev else None,
            "fraction_target_gap_gt_2R": float(np.mean([row["target_gap_m"] > 2.0 * EnvArgs.R_dc for row in ev])) if ev else None,
            "boundary_Q_contamination_abs_mean": float(np.mean(np.abs([row["boundary_Q_contamination"] for row in ev]))) if ev else None,
            "entry_minus_valid_Q_abs_mean": float(np.mean(np.abs([row["entry_minus_valid_Q"] for row in ev]))) if ev else None,
            "upload_steps_mean": float(np.mean([row["upload_steps"] for row in ev])) if ev else None,
            "duration_discount_mean": float(np.mean([row["duration_discount"] for row in ev])) if ev else None,
            "empirical_rho_q05_q95_envelope": rho,
            "empirical_bound_at_median_segment_m": empirical_bound_m,
            "domain_diameter_m": math.sqrt(EnvArgs.border_x**2 + EnvArgs.border_y**2),
        })
    payload = {
        "protocol": {
            "training_seeds": args.training_seeds,
            "scenario_seed_base": args.scenario_seed_base,
            "episodes_per_seed": args.episodes,
            "steps": args.steps,
            "checkpoint": args.checkpoint,
            "alpha3": 0.1,
            "mc": 1e-4,
            "comparison_envelope": "within-seed 5th--95th empirical quantiles",
            "warning": "Diagnostics do not prove uniform theorem assumptions.",
        },
        "seed_summaries": summaries,
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(args.output_root / "summary.json")


if __name__ == "__main__":
    main()
