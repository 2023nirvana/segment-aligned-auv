"""Full episode-boundary snapshots. Load only locally generated, trusted files."""
import os
import random
from pathlib import Path

import numpy as np
import torch


def save_full(path, agents, env, history, config):
    # Whole-object serialization preserves optimizer-to-parameter identity,
    # target networks, replay/PER, counters and environment fixed random draws.
    payload = dict(agents=agents, env=env, history=history, config=config,
                   next_episode=len(history), python_rng=random.getstate(),
                   numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                   format_version=1)
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_full(path):
    payload = torch.load(path, weights_only=False)
    assert payload['format_version'] == 1
    for agent in payload['agents']:
        assert agent.alpha_optimizer.param_groups[0]['params'][0] is agent.log_alpha
        for net, optimizer in [(agent.actor, agent.actor_optimizer),
                               (agent.q_critic, agent.q_optimizer),
                               (agent.lyap_critic, agent.lyap_optimizer)]:
            assert all(a is b for a, b in zip(net.parameters(), optimizer.param_groups[0]['params']))
    random.setstate(payload['python_rng'])
    np.random.set_state(payload['numpy_rng'])
    torch.set_rng_state(payload['torch_rng'])
    if payload['cuda_rng']:
        torch.cuda.set_rng_state_all(payload['cuda_rng'])
    return payload
