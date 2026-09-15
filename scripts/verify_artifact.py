"""Recompute manuscript evidence using only the Python standard library."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'artifacts/data'
SEEDS = (101, 202, 303, 404, 505)
T4 = 2.7764451051977987


def rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def seed_means(records, metrics, scenario_base=9000):
    expected = {(s, t) for s in SEEDS for t in range(scenario_base, scenario_base + 20)}
    keys = [(int(r['training_seed']), int(r['scenario_seed'])) for r in records]
    if len(keys) != 100 or set(keys) != expected:
        raise ValueError('Expected exactly five seeds by 20 unique paired scenarios')
    result = {}
    for seed in SEEDS:
        group = [r for r in records if int(r['training_seed']) == seed]
        # Boundary values do not exist in episodes with no service. Never impute zero.
        result[seed] = {m: stats.mean(float(r[m]) for r in group if r[m] != '') for m in metrics}
    return result


def summary(values):
    return {m: {'mean': stats.mean(v[m] for v in values.values()),
                'sd': stats.stdev(v[m] for v in values.values())}
            for m in next(iter(values.values()))}


def paired(a, b, metric='uploads'):
    diffs = [a[s][metric] - b[s][metric] for s in SEEDS]
    mean = stats.mean(diffs)
    half = T4 * stats.stdev(diffs) / math.sqrt(len(SEEDS))
    return {'seed_differences': diffs, 'mean': mean, 'ci95': [mean-half, mean+half]}


def verify_manifest():
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
    for entry in manifest['files']:
        p = ROOT / entry['path']
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Missing or modified release file: {entry["path"]}')
    return len(manifest['files'])


def verify():
    metrics = ['uploads', 'data_efficiency_mb_per_kj', 'near_collision_ratio',
               'jain_upload', 'mean_propulsion_power_w', 'collision_episode']
    benchmark = {}
    for code, label in [('sa_lac','SA-LAC'), ('lac_pure','Entry-LAC'),
                        ('sac','Entry-SAC'), ('ddpg','Entry-DDPG')]:
        records = []
        for seed in SEEDS:
            for row in rows(DATA / f'phase1_multiseed/final_test/{code}_seed_{seed}.csv'):
                row['training_seed'] = seed
                records.append(row)
        benchmark[label] = seed_means(records, metrics)
    review = DATA / 'reviewer_priority'
    benchmark['Event-SAC'] = seed_means(rows(review / 'event_sac_500_20260915/paired_test/event_sac_ep500.csv'), metrics)
    contrasts = {m: paired(benchmark['SA-LAC'], v) for m, v in benchmark.items() if m != 'SA-LAC'}
    for method, expected in [('Entry-LAC', 3.48), ('Entry-SAC', 4.30), ('Event-SAC', 2.15)]:
        assert math.isclose(contrasts[method]['mean'], expected)
    assert contrasts['Event-SAC']['ci95'][0] < 0 < contrasts['Event-SAC']['ci95'][1]
    controls = {}
    diag_metrics = ['uploads', 'boundary_continuation_q_mean', 'boundary_continuation_l_mean']
    for variant in ['both', 'q', 'l', 'none']:
        controls[variant] = seed_means(rows(review / f'paired_test/mask_ep400_{variant}.csv'), diag_metrics)
    controls['Event-SAC'] = seed_means(rows(review / 'event_aligned_sac/paired_test/event_sac_ep400.csv'), diag_metrics[:2])
    events = rows(review / 'theory_diagnostics/event_records.csv')
    motion = rows(review / 'theory_diagnostics/nonarrival_records.csv')
    assert len(events) == 587 and len(motion) == 21644
    assert all(float(r['new_error_m']) + 1e-7 >= float(r['lower_bound_new_error_m'])
               and float(r['squared_reset']) + 1e-7 >= float(r['squared_reset_lower_bound']) for r in events)
    fraction = stats.mean(float(r['drift_residual']) <= 0 for r in motion)
    assert round(100*fraction, 1) == 96.0
    radius = {}
    for value in [4, 8, 10]:
        records = rows(DATA / f'scaling_event/radius_sweep/radius_{value}.csv')
        groups = {m: seed_means([r for r in records if r['method'] == m], ['uploads'], 12000)
                  for m in ['SA-LAC', 'LAC-Pure', 'SAC', 'DDPG']}
        radius[value] = paired(groups['SA-LAC'], groups['SAC'])
        assert radius[value]['mean'] > 0
        assert (radius[value]['ci95'][0] > 0) == (value in [8, 10])
    for method in ['sa_lac', 'lac_pure', 'sac', 'ddpg']:
        for seed in SEEDS:
            learning = rows(ROOT / f'artifacts/learning/{method}_seed_{seed}.csv')
            assert [int(r['episode']) for r in learning] == list(range(500))
    workbook = ROOT / 'artifacts/trajectories/paired_rollout_locked_9pt_data.xlsx'
    for method, count in [('SA-LAC', 24), ('SAC', 19)]:
        trace = json.loads((ROOT / f'artifacts/trajectories/locked_timeline_{method}.json').read_text())
        assert trace['source_sha256'] == hashlib.sha256(workbook.read_bytes()).hexdigest()
        assert trace['training_seed'] == 101 and trace['scenario_seed'] == 9013
        assert len(trace['entries']) == len(trace['hover_at_step_start']) == 500
        assert all(len(r) == 2 for r in trace['entries'])
        assert sum(sum(r) for r in trace['entries']) == trace['uploads'] == count
        code = 'sa_lac' if method == 'SA-LAC' else 'sac'
        matched = [r for r in rows(DATA / f'phase1_multiseed/final_test/{code}_seed_101.csv')
                   if int(r['scenario_seed']) == 9013]
        assert len(matched) == 1 and float(matched[0]['uploads']) == count
    return {
        'benchmark_500': {m: summary(v) for m, v in benchmark.items()},
        'paired_uploads_500': contrasts,
        'secondary_paired_sa_minus_entry_lac': {m: paired(benchmark['SA-LAC'], benchmark['Entry-LAC'], m) for m in metrics[1:]},
        'relative_gains_percent': {m: 100 * contrasts[m]['mean'] / summary(benchmark[m])['uploads']['mean'] for m in ['Entry-LAC', 'Entry-SAC']},
        'controls_400': {m: summary(v) for m, v in controls.items()},
        'radius_transfer': radius,
        'diagnostics': {'events': len(events), 'motion_samples': len(motion), 'nonpositive_drift_fraction': fraction},
        'scope': 'Recorded two-AUV evidence; no new training, no independent Lyapunov gain claim, no fleet results',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/verification.json')
    parser.add_argument('--skip-manifest', action='store_true', help='For intentional local code edits only')
    args = parser.parse_args()
    count = None if args.skip_manifest else verify_manifest()
    report = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'PASS: {count} release files checked; benchmark, ablation, diagnostic and radius evidence verified.')
    for method, values in report['paired_uploads_500'].items():
        print(f'SA-LAC - {method}: {values["mean"]:.2f}, 95% CI {values["ci95"]}')
    print(args.output)


if __name__ == '__main__':
    main()
