"""Portable, single-job train/eval entry point; never writes to bundled evidence."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'research/experiments'
LABELS = {'SA-LAC': 'SA-LAC', 'Entry-LAC': 'LAC-Pure',
          'Entry-SAC': 'SAC', 'Entry-DDPG': 'DDPG', 'Event-SAC': 'Event-SAC',
          'Q-only': 'q_only', 'L-only': 'l_only'}


def invoke(relative, argv, overrides=None):
    path = EXP / relative
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('artifact_entry', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for key, value in (overrides or {}).items():
        setattr(module, key, value)
    sys.argv = [str(path), *map(str, argv)]
    module.main()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['train', 'eval'])
    p.add_argument('--method', choices=list(LABELS), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--n-auv', type=int, choices=[2, 3, 4], default=2)
    p.add_argument('--episodes', type=int, help='Default: 500 training / 20 evaluation')
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--checkpoint', default='final', help='For Event-SAC and Q/L ablations: numeric episode, normally 400 or 500')
    p.add_argument('--run-root', type=Path, default=ROOT / 'runs')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--resume', action='store_true', help='Only supported for full-state 3/4-AUV training')
    args = p.parse_args()
    if args.episodes is None:
        args.episodes = 500 if args.stage == 'train' else 20
    if args.episodes <= 0 or args.steps <= 0:
        p.error('Episodes and steps must be positive')
    if args.resume and (args.stage != 'train' or args.n_auv == 2):
        p.error('Full-state resume is available only for 3/4-AUV training')
    if args.n_auv > 2 and args.method not in ['SA-LAC', 'Entry-LAC']:
        p.error('The fleet protocol compares SA-LAC and Entry-LAC only')
    run_root = args.run_root.resolve()
    if run_root == ROOT / 'artifacts' or ROOT / 'artifacts' in run_root.parents:
        p.error('Refusing to write inside the bundled evidence directory')
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    import torch
    torch.set_num_threads(1)
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA was requested but is unavailable')
    code = LABELS[args.method]
    common = ['--episodes', args.episodes, '--steps', args.steps]
    if args.n_auv > 2:
        training = run_root / 'fleet/training'
        extra = ['--n-auv', args.n_auv, '--method', code, *common]
        if args.stage == 'train':
            invoke('scaling_event/train_scaling_reliable.py',
                   [*extra, '--seed', args.seed, '--output-root', training, *(['--resume'] if args.resume else [])])
        else:
            invoke('scaling_event/evaluate_fleet_r4.py',
                   [*extra, '--training-seed', args.seed, '--training-root', training,
                    '--output-root', run_root / 'fleet/paired_test', '--scenario-seed-base', 15000])
        return
    training = run_root / 'two_auv/training'
    output = run_root / 'two_auv/evaluation'
    if args.stage == 'train':
        method_dir = 'event_sac' if code == 'Event-SAC' else code.lower().replace('-', '_')
        existing = training / method_dir / f'seed_{args.seed}'
        if existing.exists() and any(existing.iterdir()):
            p.error(f'Refusing to overwrite {existing}; choose a new --run-root')
        train_output = training / 'event_sac' if args.method == 'Event-SAC' else training
        extra = [*common, '--seed', args.seed, '--output-root', train_output,
                 '--save-every', min(50, args.episodes)]
        if args.method in ['SA-LAC', 'Entry-LAC']:
            invoke('phase1_multiseed/train_salac.py', ['--method', code, *extra])
        elif args.method in ['Entry-SAC', 'Entry-DDPG']:
            invoke('phase1_multiseed/train_baseline.py', ['--method', code, *extra])
        elif args.method == 'Event-SAC':
            invoke('reviewer_priority/train_event_aligned_sac.py', extra)
        else:
            invoke('reviewer_priority/train_factorial_mask.py', ['--variant', code, *extra])
    elif args.method in ['Q-only', 'L-only', 'Event-SAC']:
        if not args.checkpoint.isdigit():
            p.error('Specify --checkpoint 400 or 500 (or another saved episode) for this method')
        extra = [*common, '--training-seeds', args.seed, '--checkpoint', args.checkpoint]
        if args.method == 'Event-SAC':
            invoke('reviewer_priority/evaluate_event_aligned_sac.py',
                   [*extra, '--training-root', training / 'event_sac',
                    '--output-root', output / 'event_sac' / f'seed_{args.seed}'])
        else:
            invoke('reviewer_priority/evaluate_reviewer_models.py',
                   [*extra, '--methods', args.method, '--tag', f'{code}_ep{args.checkpoint}_seed{args.seed}'],
                   {'RUNS': {args.method: training / code}, 'OUT': output / 'ablation',
                    'SEEDS': (args.seed,)})
    else:
        if args.checkpoint != 'final':
            p.error('This entry point evaluates the final benchmark model; use a separate 400-episode run for Table 3 endpoints')
        invoke('phase1_multiseed/evaluate_trained_seed.py',
               [*common, '--method', code, '--training-seed', args.seed],
               {'TRAINING': training, 'OUTPUT': output / 'benchmark'})


if __name__ == '__main__':
    main()
