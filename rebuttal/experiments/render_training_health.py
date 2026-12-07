"""Render the audited training initiation curves without loading checkpoints."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def render(here):
    here = Path(here)
    source = here.parent / 'audit/FAIRNESS_LEARNING_20261207.json'
    runs = json.loads(source.read_text())['runs']
    fig, ax = plt.subplots(figsize=(6.3, 2.7), layout='constrained')
    for variant, label, color in [
        ('segment_control', 'Segment control', '#2166ac'),
        ('post_upload_q_segment_l', 'Post-upload continuation', '#b45a40'),
    ]:
        selected = [r for r in runs if r['variant'] == variant]
        assert {r['seed'] for r in selected} == {101, 202, 303, 404, 505}
        values = np.asarray([r['uploads_per_episode_by_50'] for r in selected])
        assert values.shape == (5, 10)
        center, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        x = np.arange(25.5, 501, 50)
        ax.plot(x, center, marker='o', markersize=3, color=color, label=label)
        ax.fill_between(x, np.maximum(0, center-sd), center+sd, color=color, alpha=.14)
    ax.set(xlabel='Training episode (50-episode blocks)',
           ylabel='Service initiations per episode', xlim=(0, 500), ylim=(0, None))
    ax.set_xticks(np.arange(0, 501, 100))
    ax.grid(axis='y', alpha=.2)
    ax.legend(frameon=False, loc='upper left')
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(here/'figures'/f'training_health.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
