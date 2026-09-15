"""Regenerate the three empirical manuscript figures and a paired-effect preview."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

if __name__ == '__main__':
    env = dict(os.environ, MPLBACKEND='Agg', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for name in ['plot_learning.py', 'plot_trajectories.py', 'plot_diagnostics.py']:
        subprocess.run([sys.executable, str(ROOT / 'scripts' / name)], env=env, check=True)
    print('Figures written to', ROOT / 'outputs/figures')
