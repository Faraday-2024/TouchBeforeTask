"""Final holdout. Oracle interventions are isolated in this evaluator."""
import time
import numpy as np
from active import PRICE,save,bank
from belief import Model6,MISS
from exact import Exact
from online import Rare,AgentBatch
from analyze import read,col,subset,paired
from experiment import World,T
from extra import phases

SEED=652147
REPS=128
SCENES=['mix','stable','both','overlap','partial','brief','permanent']

def set_scene(w,scene):
    if scene not in ('partial','brief','permanent'):
        w.set_scene(scene)
        return
    rng=np.random.default_rng(w.seed+19)
    orig=w.line
    if scene=='brief':
        # 16 short bouts per stream, 24 steps each.
        w.line=np.zeros_like(orig)
        for j in range(w.n):
            for t in range(16):
                start=192*t+rng.integers(20,155)
                w.line[start:start+24,j]=rng.integers(1,3)
    elif scene=='permanent':
        w.line=np.zeros_like(orig)
        for j in range(w.n):
            w.line[rng.integers(400,1201):,j]=rng.integers(1,3)
    w.set_scene('mix')
    if scene=='partial':
        w.read=np.where(rng.random(w.read.shape)<.5,w.read,w.obs[...,1:])
    w.line=orig
    w.scene=scene

def recovery_stats(phase,healthy):
    # A window counts only when it has 150 uninterrupted normal time steps.
    starts=(phase==3)&np.vstack([np.ones(phase.shape[1],bool),phase[:-1]!=3])
    i,j=np.where(starts)
    n=phase.shape[1]
    ok=(i+149<T)&(phase[np.minimum(T-1,i+149),j]==3)
    # Form a complete window and require that every step belongs to that segment.
    i,j=i[ok],j[ok]
    t=i[:,None]+np.arange(150)
    full=(phase[t,j[:,None]]==3).all(1)
    j=j[full]
    ok=healthy[t[full],j[:,None]]
    hit=np.lib.stride_tricks.sliding_window_view(ok,10,axis=1).all(-1)
    latency=np.where(hit.any(1),10+hit.argmax(1),151)
    return np.bincount(j,minlength=n),np.bincount(j[latency<=150],minlength=n),np.bincount(j,weights=latency,minlength=n)

def run(w,x,label,phase=None,allow=None,schedule=None,direction=False,weight=2.,trust=False):
    n=w.n
    idx=np.arange(n)
    agent=AgentBatch(x,n,weight,trust)
    paid=np.zeros((T,n),bool)
    healthy=np.zeros_like(paid)
    totals=np.zeros((n,6))
    for t in range(T):
        healthy[t]=agent.b.argmax(1)==0
        act=agent.request(w.obs[t,:,:,0])
        requested=np.where(act==0,MISS,w.read[t,idx,(act>2).astype(int),(act-1)%2])
        pick=agent.select(requested)
        proposal=agent.review()
        # Policy receives neither the true gate nor event labels.
        use=proposal>=0
        if allow is not None: use=use&allow[t]
        if schedule is not None: use=schedule[t]
        which=agent.best
        if direction:
            which=np.where(agent.c<4,w.which[t],which)
        audit=np.where(use,which,-1)
        extra=np.where(use,w.read[t,idx,pick,which],MISS)
        agent.observe(audit,extra,w.feedback[t,idx,pick])
        regret=w.y[t,idx,pick]-w.y[t].min(1)
        loss=regret+PRICE*((act!=0).astype(float)+use)
        paid[t]=use
        totals+=np.column_stack([loss,regret,act!=0,use,use&(agent.c<4),use&(audit==0)])
    if phase is not None:
        eligible,recovered,lat=recovery_stats(phase,healthy)
        after=((phase==3)|(phase==4))
        paid_after=(paid&after).sum(0)
    else:
        eligible=recovered=lat=paid_after=np.zeros(n,int)
    e=[]
    for j in idx:
        l,r,p,a,free,s=totals[j]
        e.append(dict(scene=w.scene,method=label,rep=j,loss=l/T,regret=r/T,task=int(p),audits=int(a),
                 two=int(free),slide=int(s),after=int(paid_after[j]),eligible=eligible[j],
                 recovered=recovered[j],time_capped=int(lat[j])))
    return e,paid

def gates(w,x,phase,a):
    rng=np.random.default_rng(SEED+971)
    after=(phase==3)|(phase==4)
    counts=a.sum(0)
    periodic=np.diff(np.arange(T+1)[:,None]*counts//T,axis=0)>0
    shift=(np.arange(T)[:,None]-rng.integers(1,T,size=w.n))%T
    shifted=np.take_along_axis(a,shift,axis=0)
    trimmed=a.copy()
    for j in range(w.n):
        slots=np.flatnonzero(a[:,j])
        drop=(a[:,j]&after[:,j]).sum()
        trimmed[rng.choice(slots,drop,replace=False),j]=False
    assert np.array_equal(trimmed.sum(0),(a&~after).sum(0))
    e=[]
    for tag,opts in [('remove_recovery',dict(allow=~after)),('remove_first150',dict(allow=phase!=3)),
          ('remove_later',dict(allow=phase!=4)),('only_recovery',dict(allow=after)),
          ('delete_matched',dict(schedule=trimmed)),('delete_recovery',dict(schedule=a&~after)),
          ('same_random',dict(schedule=a,direction=True)),('periodic_best',dict(schedule=periodic)),
          ('shift_best',dict(schedule=shifted))]:
        d,s=run(w,x,tag,phase,**opts)
        if 'schedule' in opts:
            assert np.array_equal(s,opts['schedule'])
            if tag in ('periodic_best','shift_best','same_random'):
                assert np.array_equal(s.sum(0),counts)
        e+=d
    return e

def report():
    rows=read('intervention')
    boot=np.random.default_rng(61006).integers(0,REPS,size=(20000,REPS))
    summary=[]
    pairs=[]
    for scene in SCENES:
        rs=subset(rows,scene=scene)
        data={}
        for method in sorted(set(r['method'] for r in rs)):
            group=subset(rs,method=method)
            assert np.array_equal(col(group,'rep'),np.arange(REPS))
            loss=col(group,'loss')
            np.testing.assert_allclose(loss,col(group,'regret')+PRICE*(col(group,'task')+col(group,'audits'))/T,rtol=0,atol=1e-12)
            data[method]=loss
            n=int(col(group,'eligible').sum())
            k=int(col(group,'recovered').sum())
            summary.append(dict(scene=scene,method=method,loss=loss.mean(),task=col(group,'task').mean(),
                  audits=col(group,'audits').mean(),two=col(group,'two').mean(),after=col(group,'after').mean(),
                  eligible=n,success=k,recovery=k/n if n else '',time_capped=col(group,'time_capped').sum()/n if n else ''))
        for target in ['four','rare','eight','delete_matched','remove_recovery','only_recovery']:
            if target not in data: continue
            for other in data:
                if other==target: continue
                pairs.append(dict(scene=scene,method=target,other=other,**paired(data[target],data[other],boot)))
    save('intervention_summary.csv',summary)
    save('intervention_pairs.csv',pairs)

def main():
    t0=time.time()
    tr,_,te,scale=bank()
    m=Model6(tr,scale)
    w=World(te,m,scale,REPS,SEED)
    four=Exact(m)
    eight=Exact(m,True)
    rare=Rare(m)
    out=[]
    for scene in SCENES:
        set_scene(w,scene)
        phase=phases(w) if scene=='mix' else None
        for label,x,k in [('four',four,2.),('eight',eight,2.),('rare',rare,2.),
                          ('trust',four,0.),('passive',four,0.),('rare_passive',rare,0.)]:
            e,a=run(w,x,label,phase,weight=k,trust=label=='trust')
            out+=e
            if label=='four' and scene=='mix':
                out+=gates(w,x,phase,a)
        print(scene,[(z['method'],round(col(subset(out,scene=scene,method=z['method']),'loss').mean(),6))
                       for z in subset(out,scene=scene)[::REPS]],flush=True)
    save('intervention.csv',out)
    report()
    print('seconds',time.time()-t0)

if __name__=='__main__':
    main()
