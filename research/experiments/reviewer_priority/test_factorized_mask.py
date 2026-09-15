#!/usr/bin/env python3
"""Smoke tests for the controlled mask factors."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from factorized_mask_agent import FactorizedMaskHiLAC  # noqa: E402


def check(task: bool, lyap: bool, expected_q, expected_l, expected_active):
    agent = FactorizedMaskHiLAC(
        state_dim=8,
        action_dim=2,
        hidden_dim=16,
        batch_size=2,
        mask_task_q=task,
        mask_lyapunov=lyap,
    )
    event = torch.tensor([[0.0], [1.0]])
    q_event, l_event, active = agent._factor_masks(event)
    assert q_event.flatten().tolist() == expected_q
    assert l_event.flatten().tolist() == expected_l
    assert active.flatten().tolist() == expected_active


def main():
    check(False, False, [0.0, 0.0], [0.0, 0.0], [1.0, 1.0])
    check(True, False, [0.0, 1.0], [0.0, 0.0], [1.0, 1.0])
    check(False, True, [0.0, 0.0], [0.0, 1.0], [1.0, 0.0])
    check(True, True, [0.0, 1.0], [0.0, 1.0], [1.0, 0.0])
    print("factorized mask smoke tests passed")


if __name__ == "__main__":
    main()
