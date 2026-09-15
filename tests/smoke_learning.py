"""Small CPU tests of actual learner updates and trusted full-state round trips."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import random
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'core'), *[str(ROOT / 'research/experiments' / p)
               for p in ['phase1_multiseed', 'reviewer_priority', 'scaling_event']]]
import numpy as np
import torch
from segment_aligned_agent import SegmentAlignedHiLAC
from factorized_mask_agent import FactorizedMaskHiLAC
from event_aligned_sac_agent import EventAlignedSAC
from reliable_checkpoint import save_full, load_full
from test_factorized_mask import main as check_masks


def main():
    torch.set_num_threads(1)
    random.seed(71); np.random.seed(71); torch.manual_seed(71)
    check_masks()
    agents = [SegmentAlignedHiLAC(state_dim=8, action_dim=2, hidden_dim=16,
                                 batch_size=4, buffer_size=32, lambda_warmup=0),
              FactorizedMaskHiLAC(state_dim=8, action_dim=2, hidden_dim=16,
                                 batch_size=4, buffer_size=32, lambda_warmup=0,
                                 mask_task_q=True, mask_lyapunov=False),
              EventAlignedSAC(state_dim=8, action_dim=2, hidden_dim=16,
                              batch_size=4, buffer_size=32)]
    for agent in agents:
        for i in range(12):
            agent.store_transition(np.random.randn(8), np.zeros(2), 1.0,
                                   np.random.randn(8), bool(i % 3 == 0),
                                   20.0, 30.0, velocity=np.zeros(2))
        before = [p.detach().clone() for p in agent.actor.parameters()]
        for _ in range(3):
            info = agent.train()
            assert info and np.isfinite(info['actor_loss'])
        assert any(not torch.equal(a, b) for a, b in zip(before, agent.actor.parameters()))
    # Exercise the same full-object serializer used by fleet training.
    # Only the two Lyapunov agents share that checkpoint schema.
    with tempfile.TemporaryDirectory(prefix='salac-smoke-') as directory:
        path = Path(directory) / 'full_state.pt'
        save_full(path, agents[:2], {'smoke': True}, [], {'smoke': True})
        expected_random = (random.random(), np.random.rand(), torch.rand(1))
        restored = load_full(path)
        actual_random = (random.random(), np.random.rand(), torch.rand(1))
        assert expected_random[:2] == actual_random[:2]
        assert torch.equal(expected_random[2], actual_random[2])
        for original, loaded in zip(agents[:2], restored['agents']):
            assert len(original.buffer) == len(loaded.buffer)
            for a, b in zip(original.actor.parameters(), loaded.actor.parameters()):
                assert torch.equal(a, b)
    print('PASS: four mask cases, three real learner updates per agent, checkpoint/RNG round trip')


if __name__ == '__main__':
    main()
