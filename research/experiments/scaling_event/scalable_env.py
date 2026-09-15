"""Additive Phase-1 environment wrapper for 2--4 AUV scaling experiments.

The archived environment allocates arrays from ``N_AUV`` but initializes vehicle
coordinates with two hard-coded rows.  This wrapper changes only initialization
and collision-free target reassignment; the archived dynamics, acoustic model,
reward, energy accounting, and observations remain unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "core"
sys.path.insert(0, str(CODE))

from env import Env as ArchivedEnv  # noqa: E402


class ScalableEnv(ArchivedEnv):
    """Archived Phase-1 environment with valid initialization for 2--4 AUVs."""

    def __init__(self, args):
        if not 2 <= int(args.N_AUV) <= 4:
            raise ValueError("The archived USBL frequency allocation supports 2--4 AUVs.")
        super().__init__(args)

    def reset(self):
        self.FX = np.zeros(self.N_AUV)
        self.ec = np.zeros(self.N_AUV)
        self.TL = np.zeros(self.N_AUV)
        self.N_DO = 0
        self.crash = np.zeros(self.N_AUV)

        self.SoPcenter[:, 0] = np.random.randint(
            self.safe_dist, self.X_max - self.safe_dist, size=self.N_POI
        )
        self.SoPcenter[:, 1] = np.random.randint(
            self.safe_dist, self.Y_max - self.safe_dist, size=self.N_POI
        )

        # Sequential rejection sampling generalizes the original two-AUV reset.
        for i in range(self.N_AUV):
            for _ in range(10000):
                candidate = np.random.randint(
                    self.safe_dist,
                    [self.X_max - self.safe_dist, self.Y_max - self.safe_dist],
                    size=2,
                ).astype(float)
                if i == 0 or np.all(np.linalg.norm(self.xy[:i] - candidate, axis=1) >= 2 * self.safe_dist):
                    self.xy[i] = candidate
                    break
            else:
                raise RuntimeError("Could not sample separated initial AUV positions.")

        if self.enable_current:
            self._init_vortex_field()
        self.calcposit_USV()
        self.b_S = np.random.randint(0, 1000, self.N_POI)
        self.Q = np.asarray(
            [self.lda[i] * self.b_S[i] / self.Fully_buffer for i in range(self.N_POI)]
        )
        self.idx_target = np.argsort(self.Q)[-self.N_AUV :]
        self.updata = self.b_S[self.idx_target] / self.Fully_buffer
        self.target_Pcenter = self.SoPcenter[self.idx_target]
        self.target_switched = [False] * self.N_AUV
        self.get_state()
        return self.state

    def CHOOSE_AIM(self, idx=0, lamda=0.05):
        """Select the highest-scoring device not held by another AUV."""
        old_target_idx = int(self.idx_target[idx])
        self.calc_dist(idx=idx)
        score = np.asarray(
            [
                self.lda[j] * self.b_S[j] / self.Fully_buffer - lamda * self.dis[idx][j]
                for j in range(self.N_POI)
            ],
            dtype=float,
        )
        held_by_others = np.delete(self.idx_target, idx).astype(int)
        score[held_by_others] = -np.inf
        self.idx_target[idx] = int(np.argmax(score))
        self.target_Pcenter = self.SoPcenter[self.idx_target]
        self.target_switched[idx] = self.idx_target[idx] != old_target_idx
        st_idx = 2 * (self.N_AUV - 1)
        self.state[idx][st_idx : st_idx + 2] = (
            self.target_Pcenter[idx] - self.xy[idx]
        ) / np.linalg.norm(self.border)
        self.state[idx][-1] = self.N_DO / self.N_POI
        return self.state[idx]
