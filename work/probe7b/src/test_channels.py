"""Detect reversed associations without feeding oracle labels or alarm decisions to the controller."""
from pathlib import Path
import sys,os,hashlib
from datetime import datetime
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7'/'src'))
from study import World,T,bank,MISS,Model6,SuspicionAgent,save,stamp
from active import PRICE

W=128
NULL=['stable','mix','iid_s','iid_p']
TEST=NULL+['rev_s','rev_p','plus','minus']
SENSORS=['s','p']
PLANS=['base','coin','suspect']
CAL_SEED=721461
TEST_SEED=723940

def setup(w,m,case):
    w.set_scene('mix' if case=='mix' else 'stable')
    rng=np.random.default_rng(w.seed+782)
    start=rng.integers(639,1600,w.n)
    dt=np.arange(T)[:,None]-start
    active=(dt>=0)&(dt<768)
    k=-1
    if case.startswith(('iid','rev')):
        k=SENSORS.index(case[-1])
        mem=w.obs[...,0]
        raw=w.obs[...,k+1] if case.startswith('rev') else w.bad[...,k]
        p=m.pk[k]
        c=p.cumsum(-1)
        u=np.clip(1-c[mem,raw]+p[mem,raw]*rng.random(raw.shape),0,1)
        for code in range(4):
            loc=active[...,None]&(mem==code)
            w.read[...,k][loc]=np.minimum(7,np.searchsorted(c[code],u[loc],side='right'))
    elif case in ('plus','minus'):
        w.feedback+=active[...,None]*(.6 if case=='plus' else -.6)
    else:
        start[:]=-1
    return start,k

def collect(m,mem,read,feedback,coin):
    # Only requested pre-decision bins and the selected pad's post-decision data.
    n=mem.shape[1]
    a=SuspicionAgent(m,n)
    i=a.idx
    data=np.full((T,n,10),MISS,dtype=np.int8)
    obs=np.empty((T,n))
    prior=np.empty((T,n,4))
    available=np.ones(n,bool)
    for t in range(T):
        if t%16==0: available[:]=True
        prior[t]=a.b
        act=a.request(mem[t])
        first=np.where(act>0,read[t,i,(act>2).astype(int),(act-1)%2],MISS)
        pick=a.select(first)
        audit=a.review()
        extra=np.where(audit>=0,read[t,i,pick,audit],MISS)
        s=np.where(audit==0,extra,np.where((a.c>=4)&(a.c<36),first,MISS))
        p=np.where(audit==1,extra,np.where(a.c>=36,first,MISS))
        code=mem[t,i,pick]
        allowed=(s==MISS)&(p==MISS)&(audit<0)&available
        available&=~allowed
        c=coin[t]
        d=np.where(a.b[:,1]==a.b[:,2],c,(a.b[:,1]<a.b[:,2]).astype(int))
        data[t,:,:6]=np.column_stack([code,s,p,pick,act,audit])
        for col,k in [(6,c),(8,d)]:
            idx=i[allowed]
            data[t,idx,col]=k[allowed]
            data[t,idx,col+1]=read[t,idx,pick[allowed],k[allowed]]
        obs[t]=feedback[t,i,pick]
        a.observe(audit,extra,obs[t])
    return data,obs,prior

def roll(x):
    z=x.cumsum(axis=0,dtype=float)
    out=z[W-1:].copy()
    out[1:]-=z[:-W]
    return out

def measure(m,belief,code,s,p,obs):
    # Flatten time and batch for conditional forecast. No test labels or alternatives.
    flat=[j.ravel() for j in (code,s,p,obs)]
    residual=np.empty(obs.size)
    surprise=np.empty(obs.size)
    for x in range(0,obs.size,8192):
        u=slice(x,x+8192)
        j,r,l,y=[a[u] for a in flat]
        b=belief.reshape(-1,4)[u]
        z=np.einsum('nih,nh->ni',m.like[j,r,l],b)
        empty=z.sum(1)==0
        if empty.any():
            z[empty]=np.einsum('nih,nh->ni',m.like[j[empty],8,8],b[empty])
        z/=z.sum(1,keepdims=True)
        bins=(y[:,None]>=m.edges[j]).sum(1)
        pr=z[np.arange(len(bins)),bins]
        residual[u]=(z*(np.arange(8)<bins[:,None])).sum(1)+.5*pr-.5
        surprise[u]=-np.log(np.maximum(pr,1e-30))+(z*np.log(np.maximum(z,1e-30))).sum(1)
    return residual.reshape(obs.shape),surprise.reshape(obs.shape)

def metrics(m,tape,obs,prior,policy):
    code,s,p=[tape[...,j].copy() for j in range(3)]
    paid=np.zeros(s.shape,bool)
    if policy!='base':
        col=6 if policy=='coin' else 8
        chan=tape[...,col]
        paid=chan!=MISS
        s[chan==0]=tape[...,col+1][chan==0]
        p[chan==1]=tape[...,col+1][chan==1]
    r,surprise=measure(m,prior,code,s,p,obs)
    yield 'bias',abs(roll(r)/W),None
    yield 'surprise',roll(surprise)/W,None
    sign_y=np.sign(obs-m.avg[code])
    for method in ['group','sign','only_new']:
        if policy=='base' and method=='only_new':continue
        values=[]
        for j,x in enumerate((s,p)):
            effect=np.sign(m.pred[j,code,x%8]-m.avg[code])
            use=(x!=MISS)&(effect!=0)
            if method=='only_new': use&=paid
            n=roll(use)
            score=roll(-use.astype(float)*effect*(r if method=='group' else sign_y))
            values.append(np.where(n>=4,score/np.sqrt(np.maximum(n,1)),-99))
        yield method,np.maximum(*values),(values[1]>values[0]).astype(np.int8)

def trial(m,w,case,cuts=None):
    t0,target=setup(w,m,case)
    tape,obs,prior=collect(m,w.obs[...,0],w.read,w.feedback,w.which)
    np.testing.assert_array_equal(tape[...,6]==MISS,tape[...,8]==MISS)
    audit=(tape[...,5]>=0).sum(0)
    task=(tape[...,4]!=0).sum(0)
    regret=(np.take_along_axis(w.y,tape[...,3,None],axis=2)[...,0]-w.y.min(2)).mean(0)
    delta=np.arange(T)[:,None]-t0
    window=(delta>=0)&(delta<384)&(t0>=0)
    j=np.arange(w.n)
    rows=[]
    for policy in PLANS:
        col=6 if policy=='coin' else 8
        new=(tape[...,col]!=MISS)&(policy!='base')
        cost=regret+(audit+task+new.sum(0))*PRICE/T
        focus=((tape[...,1+max(target,0)]!=MISS)&window).sum(0)
        added=(new&window&(tape[...,col]==target)).sum(0)
        if target<0:focus.fill(0)
        for method,score,pred in metrics(m,tape,obs,prior,policy):
            peak=score.max(0)
            if cuts is None:
                rows.extend(dict(case=case,plan=policy,method=method,rep=i,peak=peak[i]) for i in j)
                continue
            threshold=cuts[policy,method]
            alarm=score>threshold
            idx=alarm.argmax(0)
            first=np.where(alarm.any(0),idx+W-1,T)
            guess=np.full(w.n,-1) if pred is None else np.where(first<T,pred[idx,j],-1)
            early=(first<t0)
            hit=(first>=t0)&(first<t0+384)&(t0>=0)
            for i in j:
                rows.append(dict(case=case,plan=policy,method=method,rep=i,peak=peak[i],threshold=threshold,
                    first=int(first[i]),start=int(t0[i]),target=target,guess=int(guess[i]),
                    alarm=int(first[i]<T),early=int(early[i]),hit=int(hit[i]),
                    correct=int(hit[i] and guess[i]==target) if target>=0 and pred is not None else '',
                    base_focus=int(focus[i]),extra_focus=int(added[i]),extra=int(new[:,i].sum()),
                    task=int(task[i]),audit=int(audit[i]),regret=regret[i],loss=cost[i]))
    return rows

def main():
    assert hashlib.sha256(Path('results/bank.csv').read_bytes()).hexdigest()=='a0ecf4a7efa37eb4da656fe2b11e540c3f55ac3a0a531a2c35401ae0d8402401'
    tr,va,te,scale=bank()
    m=Model6(tr,scale,q=2)
    w=World(va,m,scale,96,CAL_SEED)
    cal=[]
    for case in NULL:
        cal+=trial(m,w,case)
        print(stamp(),'cal',case,flush=True)
    save('cal',cal)
    groups={}
    for r in cal:
        groups.setdefault((r['plan'],r['method']),{}).setdefault(r['case'],[]).append(r['peak'])
    cuts={k:max(np.quantile(x,.95,method='higher') for x in g.values()) for k,g in groups.items()}
    save('thresholds',[dict(plan=p,method=s,cut=v) for (p,s),v in cuts.items()])
    del w
    w=World(te,m,scale,128,TEST_SEED)
    for case in TEST:
        rows=trial(m,w,case,cuts)
        save('scores_'+case,rows)
        print(stamp(),'test',case,len(rows),flush=True)

if __name__=='__main__':
    lock=Path('results/run.lock')
    if Path('results/scores_minus.csv').exists(): raise SystemExit('Archive protected. Use a clean directory.')
    with lock.open('x') as f: f.write(str(os.getpid())+' '+stamp())
    try: main()
    finally: lock.unlink(missing_ok=True)
