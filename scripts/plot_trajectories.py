"""Publication figures from locked trajectories and complete paired evaluations."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from openpyxl import load_workbook

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE
OUT = ROOT / 'outputs' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / 'artifacts/trajectories/paired_rollout_locked_9pt_data.xlsx'
SEEDS = [101, 202, 303, 404, 505]
T4 = 2.7764451051977987
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8, 'axes.labelsize':8,
                     'xtick.labelsize':7, 'ytick.labelsize':7, 'axes.linewidth':.6,
                     'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'savefig.facecolor':'white', 'axes.unicode_minus':False})
COLORS = ['#0072B2','#D55E00']
inputs = [SOURCE]


def export(fig, stem):
    for ext in ['pdf','png','svg']:
        fig.savefig(OUT / f'{stem}.{ext}', dpi=400, bbox_inches='tight', pad_inches=.025)
    plt.close(fig)


def trajectories():
    wb=load_workbook(SOURCE, read_only=True, data_only=True)
    def sheet(key):
        return np.asarray(list(wb[key].values)[1:], dtype=float)
    fig=plt.figure(figsize=(3.5,2.45))
    for panel,method in enumerate(['SA-LAC','SAC']):
        left=.125+panel*.465
        ax=fig.add_axes([left,.43,.375,.43])
        devices=sheet(method+'_devices')
        ax.scatter(devices[:,0],devices[:,1],s=6,c='#BABABA',lw=0,zorder=1)
        usv=sheet(method+'_USV')
        ax.plot(usv[:,1],usv[:,2],ls=':',c='#789878',lw=.7,zorder=1)
        for i,color in enumerate(COLORS,1):
            xy=sheet(f'{method}_AUV{i}')[:,1:3]
            ax.plot(xy[:,0],xy[:,1],c=color,lw=.95,ls='-' if i==1 else '--',zorder=2)
            ax.scatter(*xy[0],s=12,marker='D',facecolor='white',edgecolor=color,lw=.7,zorder=3)
            ax.scatter(*xy[-1],s=12,marker='s',color=color,lw=0,zorder=3)
        ax.set(xlim=(0,200),ylim=(0,200),xticks=[0,100,200],yticks=[0,100,200],xlabel='$x$ (m)')
        ax.set_aspect('equal')
        ax.tick_params(length=2,pad=1)
        ax.xaxis.labelpad=1
        if panel==0: ax.set_ylabel('$y$ (m)',labelpad=1)
        else: ax.set_yticklabels([])
        ax.grid(c='#E6E6E6',lw=.4)
        name='SA-LAC' if panel==0 else 'Entry-SAC'
        ax.set_title(f'({chr(97+panel)}) {name}',fontsize=8,pad=14)
        ax.text(.5,1.025,('24' if panel==0 else '19')+' service entries',ha='center',transform=ax.transAxes,fontsize=7.5,fontweight='bold')
        p=ROOT/'artifacts/trajectories'/f'locked_timeline_{method}.json'
        inputs.append(p)
        trace=json.loads(p.read_text())
        assert trace['matches_locked_positions']
        phase=np.asarray(trace['hover_at_step_start'],dtype=bool)
        entries=np.asarray(trace['entries'],dtype=bool)
        assert phase.shape == (500,2) and entries.sum()==(24 if panel==0 else 19)
        tx=fig.add_axes([left,.17,.375,.11])
        for i,color in enumerate(COLORS):
            row=1-i
            tx.broken_barh([(0,500)],(row-.32,.64),facecolors='#EEEEEE')
            changes=np.diff(np.r_[False,phase[:,i],False].astype(int))
            starts=np.flatnonzero(changes==1); ends=np.flatnonzero(changes==-1)
            tx.broken_barh(list(zip(starts,ends-starts)),(row-.32,.64),facecolors=color)
            tx.scatter(np.flatnonzero(entries[:,i])+1,np.full(entries[:,i].sum(),row),marker='|',s=12,color='#222222',lw=.6)
        tx.set(xlim=(0,500),ylim=(-.5,1.5),xticks=[0,250,500],yticks=[1,0],yticklabels=['1','2'],xlabel='Step')
        tx.tick_params(length=2,pad=1)
        tx.xaxis.labelpad=1
        if panel==0: tx.set_ylabel('AUV',fontsize=7,labelpad=2)
        for s in ['left','right','top']:tx.spines[s].set_visible(False)
    fig.text(.55,.015,'Colored: upload   Gray: motion   |: service entry',ha='center',fontsize=6.5)
    export(fig,'paired_rollout_r4')


def rows(path):
    inputs.append(path)
    with path.open() as handle:return list(csv.DictReader(handle))


def effect(samples):
    a=np.asarray(samples)
    return a.mean(),T4*a.std(ddof=1)/np.sqrt(5)


def paired_preview():
    # Separate preview: not silently inserted into the short paper before fleet results.
    data=ROOT/'artifacts/data'
    means={}
    for method in ['sa_lac','lac_pure','sac']:
        means[method]=[]
        for seed in SEEDS:
            r=rows(data/f'phase1_multiseed/final_test/{method}_seed_{seed}.csv')
            assert len(r)==20 and {int(x['scenario_seed']) for x in r}==set(range(9000,9020))
            means[method].append(np.mean([float(x['uploads']) for x in r]))
    r=rows(data/'reviewer_priority/event_sac_500_20260915/paired_test/event_sac_ep500.csv')
    means['event_sac']=[np.mean([float(x['uploads']) for x in r if int(x['training_seed'])==s]) for s in SEEDS]
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.45))
    fig.subplots_adjust(left=.11,right=.98,bottom=.26,top=.83,wspace=.4)
    ax=axes[0]
    for i,(key,label,color) in enumerate([('lac_pure','Entry-LAC','#0072B2'),('sac','Entry-SAC','#009E73'),('event_sac','Event-SAC','#CC79A7')]):
        d=np.asarray(means['sa_lac'])-means[key]; mean,half=effect(d)
        ax.scatter(d,i+np.linspace(-.12,.12,5),s=17,c=color,alpha=.55,zorder=3)
        ax.errorbar(mean,i,xerr=half,fmt='D',color=color,capsize=3,ms=4,lw=1.3,zorder=4)
    ax.axvline(0,c='#777777',lw=.8,ls='--')
    ax.set(yticks=[0,1,2],yticklabels=['Entry-LAC','Entry-SAC','Event-SAC'],xlabel='SA-LAC minus comparator (entries/episode)',ylim=(2.5,-.5))
    ax.set_title('(a) Task gains after 500 episodes',loc='left',fontsize=9)
    ax.grid(axis='x',c='#E6E6E6',lw=.5)
    ax=axes[1]
    for radius in [4,8,10]:
        raw=rows(data/f'scaling_event/radius_sweep/radius_{radius}.csv')
        delta=[]
        for seed in SEEDS:
            values={}
            for method in ['SA-LAC','SAC']:
                group=[x for x in raw if int(x['training_seed'])==seed and x['method']==method]
                assert len(group)==20 and {int(x['scenario_seed']) for x in group}==set(range(12000,12020))
                values[method]=np.mean([float(x['uploads']) for x in group])
            delta.append(values['SA-LAC']-values['SAC'])
        mean,half=effect(delta)
        ax.scatter(radius+np.linspace(-.12,.12,5),delta,s=17,color=COLORS[0],alpha=.5)
        ax.errorbar(radius,mean,yerr=half,fmt='D',c=COLORS[0],ms=4,capsize=3,lw=1.3)
    ax.axhline(0,c='#777777',lw=.8,ls='--')
    ax.axvline(6,c='#999999',lw=.8,ls=':')
    ax.text(6.1,.98,'Training: 6 m',transform=ax.get_xaxis_transform(),va='top',fontsize=7)
    ax.set(xlim=(3,11),xticks=[4,6,8,10],xlabel='Communication radius (m)',ylabel='SA-LAC minus Entry-SAC\n(entries/episode)')
    ax.set_title('(b) Frozen-policy radius transfer',loc='left',fontsize=9)
    ax.grid(axis='y',c='#E6E6E6',lw=.5)
    fig.text(.5,.015,'Dots: five training seeds. Diamonds/whiskers: mean paired difference and 95% t interval.\n20 paired tests per seed within each panel; test scenarios differ between panels.',ha='center',va='bottom',fontsize=6.7)
    export(fig,'paired_evidence_r4_preview')


if __name__=='__main__':
    trajectories()
    paired_preview()
    (OUT/'evidence_r4_provenance.json').write_text(json.dumps({
        'inputs':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        'locked_case':[101,9013], 'training_seeds':SEEDS, 'interval':'paired seed-level 95% Student t, df=4',
        'case_selection':'unchanged from R3; full positions independently matched',
        'fleet_results_included':False},indent=2))
