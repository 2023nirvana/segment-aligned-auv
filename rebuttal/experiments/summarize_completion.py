#!/usr/bin/env python3
"""Publish only complete 5-seed x 20-scenario cells; never pool episodes as n=100."""
from collections import defaultdict
import csv
import fcntl
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
METRICS = ['upload_initiations','completed_uploads','completed_payload_mb','timer_accounted_payload_mb',
           'entry_credited_mb','sensor_residual_mb','inflight_residual_mb','overflow_mb',
           'uncredited_cleared_mb','duplicate_credit_mb','energy_kj','completed_payload_mb_per_kj',
           'jain_initiations','nearsep_percent','overflow_node_fraction']


def main():
    groups = defaultdict(dict)
    all_rows=[]
    for path in sorted((HERE/'results').glob('*_ep*_seed*_gain*.json')):
        data = json.loads(path.read_text())
        rows = data['episodes']
        all_rows.extend(rows)
        if len(rows)!=20 or {r['scenario_seed'] for r in rows} != set(range(9000,9020)):
            continue
        row=rows[0]
        key=(row['method'],row['checkpoint'],row['current_gain'])
        groups[key][row['training_seed']]={m:mean(r[m] for r in rows) for m in METRICS}
    summary=[]
    seed_rows=[]
    for (method,ep,gain), seeds in groups.items():
        if set(seeds)!={101,202,303,404,505}: continue
        seed_rows.extend(dict(method=method,checkpoint=ep,current_gain=gain,training_seed=s,**v)
                         for s,v in sorted(seeds.items()))
        for metric in METRICS:
            values=[seeds[s][metric] for s in sorted(seeds)]
            summary.append(dict(method=method,checkpoint=ep,current_gain=gain,metric=metric,
                                mean=mean(values),sd=stdev(values),n_seeds=5,n_scenarios_per_seed=20))
    paired=[]
    for (method,ep,gain), seeds in groups.items():
        if method in ['SA-LAC','Fresh-SA-LAC'] or len(seeds)!=5: continue
        reference='Fresh-SA-LAC' if method=='Fresh-post-upload' else 'SA-LAC'
        ref=groups.get((reference,ep,gain),{})
        if len(ref)!=5: continue
        for metric in METRICS:
            delta=[ref[s][metric]-seeds[s][metric] for s in sorted(seeds)]
            center=mean(delta); half=2.776445105*stdev(delta)/math.sqrt(5)
            paired.append(dict(reference=reference,comparator=method,checkpoint=ep,current_gain=gain,metric=metric,
                               difference_salac_minus_comparator=center,ci95_low=center-half,
                               ci95_high=center+half,seed_differences=delta))
    factorial=[]
    cells=[groups.get((m,400,0.),{}) for m in ['Entry-LAC','Q-only','L-only','SA-LAC']]
    if all(set(c)=={101,202,303,404,505} for c in cells):
        for metric in METRICS:
            effects={k:[] for k in ['Q alignment','L alignment','Q x L interaction']}
            for s in [101,202,303,404,505]:
                y00,y10,y01,y11=[c[s][metric] for c in cells]
                effects['Q alignment'].append(.5*((y10-y00)+(y11-y01)))
                effects['L alignment'].append(.5*((y01-y00)+(y11-y10)))
                effects['Q x L interaction'].append(y11-y10-y01+y00)
            for effect,values in effects.items():
                center=mean(values);half=2.776445105*stdev(values)/math.sqrt(5)
                factorial.append(dict(metric=metric,effect=effect,mean=center,ci95_low=center-half,
                                      ci95_high=center+half,seed_effects=values))
    for stem,rows in [('method_summary',summary),('paired_effects',paired),('seed_summary',seed_rows),('factorial_effects',factorial)]:
        (HERE/'results'/f'{stem}.json').write_text(json.dumps(rows,indent=2))
        if rows:
            with (HERE/'results'/f'{stem}.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (HERE/'results'/'aggregation_status.json').write_text(json.dumps(dict(complete_cells=len(summary)//len(METRICS),
        complete_seed_runs=sum(len(v) for v in groups.values()),complete_paired_cells=len(paired)//len(METRICS)),indent=2))
    if all_rows:
        scalar_rows=[{k:v for k,v in r.items() if k!='services'} for r in all_rows]
        with (HERE/'results/episodes_all.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=sorted({k for r in scalar_rows for k in r}))
            writer.writeheader();writer.writerows(scalar_rows)
    expected={'SA-LAC':23.0,'Entry-LAC':19.5,'Entry-SAC':18.7,'Event-SAC':20.8}
    gate=[]
    for method,target in expected.items():
        selected=[r for r in summary if r['method']==method and r['checkpoint']==500 and r['current_gain']==0 and r['metric']=='upload_initiations']
        if selected:
            value=selected[0]['mean'];gate.append(dict(method=method,submitted_rounded_mean=target,
                measured_mean=value,absolute_difference=abs(value-target),within_rounding=abs(value-target)<=.051))
    audit=dict(submitted_mean_gate=gate,all_main_cells_complete=len(gate)==4,
               submitted_mean_gate_passed=len(gate)==4 and all(x['within_rounding'] for x in gate),
               max_conservation_error_mb=max((abs(r['conservation_error_mb']) for r in all_rows),default=0),
               episodes_checked=len(all_rows))
    (HERE/'results/replay_audit.json').write_text(json.dumps(audit,indent=2))
    subprocess.run([sys.executable,str(HERE/'plot_completion.py')],check=True)


if __name__=='__main__':
    (HERE/'results').mkdir(exist_ok=True)
    with (HERE/'results/summary.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
