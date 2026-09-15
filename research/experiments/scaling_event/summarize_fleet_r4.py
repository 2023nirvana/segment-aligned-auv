"""Accept only a complete 3/4-AUV paired study; export all prespecified endpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'research/data/fleet_r4_20260915'
SEEDS = [101, 202, 303, 404, 505]
METHODS = ['SA-LAC', 'LAC-Pure']
METRICS = ['uploads', 'uploads_per_auv', 'jain_upload', 'data_efficiency_mb_per_kj',
           'mean_propulsion_power_w', 'near_pair_ratio', 'collision_episode',
           'overflow_ratio', 'asynchronous_mixed_mode_ratio', 'concurrent_upload_ratio']
T4 = 2.7764451051977987


def main():
    global DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'runs/fleet')
    args = parser.parse_args()
    DATA = args.data_root.resolve()
    values={}; sources={}
    for fleet in [3,4]:
        for method in METHODS:
            for seed in SEEDS:
                key=f'nauv_{fleet}_{method.lower().replace("-", "_")}_seed_{seed}'
                status_path=DATA/'status'/f'{key}.json'
                if status_path.exists():
                    status=json.loads(status_path.read_text())
                    assert status['stage']=='complete', f'Incomplete run: {key}'
                run=DATA/'training'/f'nauv_{fleet}'/method.lower().replace('-', '_')/f'seed_{seed}'
                history=json.loads((run/'training_history.json').read_text())
                assert [r['episode'] for r in history['episodes']]==list(range(500)),key
                assert history['config']['checkpoint_protocol'].startswith('full objects'),key
                p=DATA/'paired_test'/f'{key}.csv'
                with p.open() as handle: rows=list(csv.DictReader(handle))
                assert len(rows)==20 and {int(r['scenario_seed']) for r in rows}==set(range(15000,15020)),key
                assert all(r['method']==method and int(r['n_auv'])==fleet and int(r['training_seed'])==seed for r in rows),key
                measurements={m:[float(r[m]) for r in rows] for m in METRICS}
                assert all(np.isfinite(a).all() for a in measurements.values()),key
                values[fleet,method,seed]={m:statistics.mean(a) for m,a in measurements.items()}
                sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
                protocol=json.loads(p.with_suffix('.json').read_text())['protocol']
                for name,digest in protocol['checkpoint_sha256'].items():
                    assert hashlib.sha256((run/name).read_bytes()).hexdigest()==digest
    out=DATA/'summary';out.mkdir(exist_ok=True)
    records=[]
    for fleet in [3,4]:
        for metric in METRICS:
            a=np.array([values[fleet,'SA-LAC',s][metric] for s in SEEDS])
            b=np.array([values[fleet,'LAC-Pure',s][metric] for s in SEEDS])
            diff=a-b;half=T4*diff.std(ddof=1)/np.sqrt(5)
            records.append(dict(n_auv=fleet,metric=metric,sa_mean=a.mean(),sa_sd=a.std(ddof=1),
                                entry_mean=b.mean(),entry_sd=b.std(ddof=1),paired_difference=diff.mean(),
                                ci95_low=diff.mean()-half,ci95_high=diff.mean()+half,
                                seed_differences=diff.tolist()))
    (out/'summary.json').write_text(json.dumps(dict(results=records,source_sha256=sources,
        protocol='5 training seeds × 20 tests, fixed 500-episode final models; no checkpoint or scenario selection',
        scope='3/4 AUV use ScalableEnv; do not join old 2-AUV values into a fleet-only causal sweep'),indent=2))
    with (out/'paired_effects.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(7.16,2.5))
    for ax,metric,label in zip(axes,METRICS[:3],['Total service entries','Entries per AUV','Jain upload balance']):
        for fleet in [3,4]:
            for method,offset,color in [('SA-LAC',-.12,'#0072B2'),('LAC-Pure',.12,'#D55E00')]:
                a=np.array([values[fleet,method,s][metric] for s in SEEDS])
                ax.scatter(fleet+offset+np.linspace(-.04,.04,5),a,color=color,alpha=.5,s=12)
                ax.errorbar(fleet+offset,a.mean(),yerr=T4*a.std(ddof=1)/np.sqrt(5),fmt='D',ms=4,capsize=3,c=color,
                            label=('SA-LAC' if method=='SA-LAC' else 'Entry-LAC') if fleet==3 else None)
        ax.set(xticks=[3,4],xlabel='Number of AUVs',ylabel=label,xlim=(2.6,4.4))
        ax.grid(axis='y',c='#E6E6E6',lw=.5)
    axes[0].legend(frameon=False,fontsize=7)
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(out/f'fleet_r4.{ext}',dpi=400,bbox_inches='tight')
    plt.close(fig)
    print('PASS: complete fleet study validated and summarized:',out,flush=True)


if __name__=='__main__':main()
