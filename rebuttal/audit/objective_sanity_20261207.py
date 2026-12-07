#!/usr/bin/env python3
"""Read-only CPU objective counterexample, using the unmodified archived Env.

These hand policies have access to exact positions. They are objective probes,
not trained baselines. Every policy sees the same initial environment and RNG
state within each scenario. All five predeclared seeds are retained.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import copy, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'core'))
from env import Env

SEEDS=list(range(9000,9005))
POLICIES={'orbit_min':1.2,'serve_min':1.2,'serve_mid':1.7,'serve_max':2.2}
T=500
GAMMA=.99
RADIUS=6.1

def action(env,i,policy,speed):
    diff=env.target_Pcenter[i]-env.xy[i]
    r=float(np.linalg.norm(diff))
    theta=math.atan2(diff[1],diff[0])
    if policy=='orbit_min' and r<speed+RADIUS:
        # Endpoint lies exactly on a 6.1 m circle; no stopping or sub-minimum speed.
        cosine=np.clip((r*r+speed*speed-RADIUS*RADIUS)/(2*r*speed),-1.,1.)
        theta+=math.acos(float(cosine))
    theta=(theta+math.pi)%(2*math.pi)-math.pi
    return np.array([2*(speed-env.V_min)/(env.V_max-env.V_min)-1,theta/math.pi])

np.random.seed(17001)
cfg=SimpleNamespace(n_s=30,N_AUV=2,border_x=200.,border_y=200.,R_dc=6.,episode_length=T,Q=2.,alpha=.05,enable_current=False)
start=time.monotonic()
base=Env(cfg)
rows=[]
for seed in SEEDS:
    # Fixed simulator parameters, fresh scenario geometry/initial buffers.
    np.random.seed(seed)
    base.Ft=0
    base.reset()
    initial_rng=np.random.get_state()
    initial_distance=np.linalg.norm(base.xy-base.target_Pcenter,axis=1).tolist()
    for policy,speed in POLICIES.items():
        env=copy.deepcopy(base,memo={id(base.tidewave):base.tidewave})
        np.random.set_state(initial_rng)
        hovering=[False,False]; remaining=[0,0]
        entries=completed=0
        discounted_reward=np.zeros(2); undiscounted_reward=np.zeros(2)
        distance_sum=np.zeros(2); motion_count=np.zeros(2,dtype=int)
        distance_penalty=np.zeros(2); energy_penalty=np.zeros(2); entry_bonus=np.zeros(2)
        new_target_distances=[]
        for t in range(T):
            acts=[np.zeros(2) if hovering[i] else action(env,i,policy,speed) for i in range(2)]
            env.posit_change([x.copy() for x in acts],hovering)
            _,rewards,done,rates,_,_=env.step_move(hovering)
            for i in range(2):
                if not hovering[i]:
                    discounted_reward[i]+=(GAMMA**t)*float(rewards[i])
                    undiscounted_reward[i]+=float(rewards[i])
                    d=float(np.linalg.norm(env.xy[i]-env.target_Pcenter[i]))
                    motion_count[i]+=1; distance_sum[i]+=d
                    distance_penalty[i]-=(GAMMA**t)*.5*d
                    energy_penalty[i]-=(GAMMA**t)*.08*float(env.ec[i])
                    entry_bonus[i]+=(GAMMA**t)*15*float(done[i])
                    if done[i]:
                        entries+=1
                        remaining[i]=max(1,math.ceil(cfg.Q*float(env.updata[i])/max(float(rates[i]),1e-6)))
                        hovering[i]=True
                else:
                    remaining[i]-=1
                    if remaining[i]==0:
                        completed+=1
                        hovering[i]=False
                        env.CHOOSE_AIM(idx=i,lamda=cfg.alpha)
                        new_target_distances.append(float(np.linalg.norm(env.xy[i]-env.target_Pcenter[i])))
            env.Ft=t+1
        row=dict(seed=seed,policy=policy,speed=speed,initial_distances=initial_distance,
            completed=completed,entries=entries,discounted_motion_return=discounted_reward.tolist(),
            mean_discounted_motion_return=float(discounted_reward.mean()),
            undiscounted_motion_return=undiscounted_reward.tolist(),motion_count=motion_count.tolist(),
            mean_motion_distance=(distance_sum/motion_count).tolist(),
            discounted_distance_penalty=distance_penalty.tolist(),discounted_energy_penalty=energy_penalty.tolist(),
            discounted_entry_bonus=entry_bonus.tolist(),new_target_distances=new_target_distances,
            wall_seconds=time.monotonic()-start)
        rows.append(row)
        print(json.dumps({k:row[k] for k in ['seed','policy','completed','mean_discounted_motion_return','wall_seconds']}),flush=True)
summary={policy:{'completed_mean':float(np.mean([x['completed'] for x in rows if x['policy']==policy])),
                  'discounted_motion_return_mean':float(np.mean([x['mean_discounted_motion_return'] for x in rows if x['policy']==policy]))} for policy in POLICIES}
out=dict(protocol=dict(seeds=SEEDS,steps=T,gamma=GAMMA,orbit_radius=RADIUS,constructor_seed=17001,
    observation='Exact-position hand policy; objective probe, not trained-performance comparison',
    entropy='No entropy reward; compare environment task-return component',
    reward='Same movement-only reward, zero during forced upload',
    matched='Each scenario clones the same unmodified Env and resets identical RNG'),summary=summary,rows=rows)
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2))
print(json.dumps(summary,indent=2))
