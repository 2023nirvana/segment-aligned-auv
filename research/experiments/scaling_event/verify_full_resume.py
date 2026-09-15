"""Compare uninterrupted/resumed complete training states, not just final rewards."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / 'research/experiments/phase1_multiseed'),
               str(ROOT / 'core')]
from reliable_checkpoint import load_full


def equal(a, b, path='state'):
    if isinstance(a, (torch.nn.Module, torch.optim.Optimizer)):
        equal(a.state_dict(), b.state_dict(), path)
    elif isinstance(a, torch.Tensor):
        assert torch.equal(a, b), path
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b, equal_nan=True), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            equal(a[key], b[key], f'{path}.{key}')
    elif isinstance(a, (list, tuple, deque)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, f'{path}[{i}]')
    elif hasattr(a, '__dict__'):
        equal(vars(a), vars(b), path)
    else:
        assert a == b or (isinstance(a, float) and np.isnan(a) and np.isnan(b)), path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('continuous', type=Path)
    parser.add_argument('resumed', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    a, b = load_full(args.continuous), load_full(args.resumed)
    for field in ['next_episode', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng', 'env']:
        equal(a[field], b[field], field)
    for x, y in zip(a['history'], b['history']):
        equal({k: v for k, v in x.items() if k != 'elapsed_seconds'},
              {k: v for k, v in y.items() if k != 'elapsed_seconds'}, 'history')
    for i, (x, y) in enumerate(zip(a['agents'], b['agents'])):
        assert x.update_count > 0 and len(x.buffer) > 1000
        equal(vars(x), vars(y), f'agent[{i}]')
    result = dict(status='PASS', comparison='exact equality', agents=len(a['agents']),
                  completed_episodes=a['next_episode'], device=str(next(a['agents'][0].actor.parameters()).device),
                  update_counts=[x.update_count for x in a['agents']],
                  checked='all networks/targets, optimizers, entropy binding, replay/PER, counters, metrics, environment and RNG',
                  continuous=str(args.continuous), resumed=str(args.resumed))
    args.report.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
