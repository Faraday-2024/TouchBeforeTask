"""Stage 7A. Run from work/probe7. No hidden labels passed to the forecasting code."""
import os,sys,hashlib,csv,json,time
from pathlib import Path
from datetime import datetime
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parent/'probe6'/'src'))
from active import bank
from belief import Model6,MISS
from suspicion import SuspicionAgent
from experiment import World,T

STAT=['direction','surprise','entropy']
CASES=['stable','mix','noise','positive','negative','mirror','both']
W=128
def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')
def save(name,data):
    path=Path('results')/(name+'.csv')
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)
    tmp.replace(path)

def scene(w,m,name):
    w.set_scene(name if name in ('mix','noise','both') else 'stable')
    rng=np.random.default_rng(w.seed+314)
    start=rng.integers(639,1600,size=w.n)
    mask=((np.arange(T)[:,None]-start)>=0)&((np.arange(T)[:,None]-start)<768)
    if name in ('positive','negative'):
        w.feedback+=(.6 if name=='positive' else -.6)*mask[:,:,None]
    elif name=='mirror':
        code=w.obs[...,0]
        bins=w.obs[...,1]
        probs=m.pk[0]
        cum=probs.cumsum(-1)
        rev=1-cum[code,bins]+probs[code,bins]*rng.random(code.shape)
        for j in range(4):
            loc=mask[:,:,None]&(code==j)
            w.read[...,0][loc]=np.minimum(7,np.searchsorted(cum[j],rev[loc],side='right'))
    elif name=='both':
        start=np.argmax(w.state==3,axis=0)
    else:
        start[:]=-1
    return start

def forecast(a,act,extra):
    m=a.x.m
    code=a.mem[a.idx,a.pick]
    s=np.where(act==0,extra,np.where((a.c>=4)&(a.c<36),a.read,MISS))
    p=np.where(act==1,extra,np.where(a.c>=36,a.read,MISS))
    z=np.einsum('nih,nh->ni',m.like[code,s,p],a.b)
    empty=z.sum(1)==0
    if empty.any():
        z[empty]=np.einsum('nih,nh->ni',m.like[code[empty],MISS,MISS],a.b[empty])
    return code,z/z.sum(1,keepdims=True),empty

def replay(w,m):
    a=SuspicionAgent(m,w.n)
    j=a.idx
    steps=np.empty((T,w.n,3))
    miss=np.zeros(w.n,int)
    extra_count=np.zeros(w.n,int)
    bins=np.arange(8)
    for t in range(T):
        act=a.request(w.obs[t,:,:,0])
        first=np.where(act==0,MISS,w.read[t,j,(act>2).astype(int),(act-1)%2])
        pick=a.select(first)
        audit=a.review()
        extra=np.where(audit<0,MISS,w.read[t,j,pick,audit])
        code,pr,empty=forecast(a,audit,extra)
        # Only now is the chosen object's feedback available.
        obs=w.feedback[t,j,pick]
        y=(obs[:,None]>=m.edges[code]).sum(1)
        prob=pr[j,y]
        residual=(pr*(bins<y[:,None])).sum(1)+.5*prob-.5
        entropy=-(pr*np.log(np.maximum(1e-30,pr))).sum(1)
        a.observe(audit,extra,obs)
        steps[t,:,0]=residual
        steps[t,:,1]=-np.log(np.maximum(1e-30,prob))-entropy
        steps[t,:,2]=-(a.b*np.log(a.b)).sum(1)
        miss+=empty
        extra_count+=audit>=0
    total=steps.cumsum(axis=0)
    roll=(total[W-1:]-np.concatenate([np.zeros_like(total[:1]),total[:-W]],axis=0))/W
    roll[:,:,0]=np.abs(roll[:,:,0])
    assert np.isfinite(roll).all()
    return roll,miss,extra_count

def evaluate(w,m,case,th):
    start=scene(w,m,case)
    x,missing,paid=replay(w,m)
    cross=x>th
    when=np.where(cross.any(0),W-1+cross.argmax(0),T)
    rows=[]
    for k,stat in enumerate(STAT):
        for j in range(w.n):
            onset=int(start[j])
            first=int(when[j,k])
            active=onset>=0
            hit=active and onset<=first<onset+384
            rows.append(dict(case=case,method=stat,rep=j,peak=x[:,j,k].max(),threshold=th[k],
                first_step=first+1 if first<T else '',onset=onset+1 if active else '',
                alarm=int(first<T),early=int(active and first<onset),hit=int(hit) if active else '',
                delay=first-onset+1 if hit else '',fallback=int(missing[j]),audits=int(paid[j])))
    return rows

def summarize(rows):
    out=[]
    for case in CASES:
        for stat in STAT:
            block=[r for r in rows if r['case']==case and r['method']==stat]
            delays=[r['delay'] for r in block if r['delay']!='']
            out.append(dict(case=case,method=stat,n=len(block),alarms=sum(r['alarm'] for r in block),
                early=sum(r['early'] for r in block),hits=len(delays) if block[0]['onset']!='' else '',
                median_hit_delay=float(np.median(delays)) if delays else '',
                off_support=sum(r['fallback'] for r in block),mean_audits=np.mean([r['audits'] for r in block])))
    return out

def main():
    assert hashlib.sha256(Path('results/bank.csv').read_bytes()).hexdigest()=='a0ecf4a7efa37eb4da656fe2b11e540c3f55ac3a0a531a2c35401ae0d8402401'
    tr,va,te,scale=bank()
    # The exact information policy never queries the approximate value lookup table.
    m=Model6(tr,scale,q=2)
    w=World(va,m,scale,96,710731)
    cal=[]
    cut=[]
    for case in ('stable','mix'):
        scene(w,m,case)
        peaks=replay(w,m)[0].max(0)
        cut.append(np.quantile(peaks,.95,axis=0,method='higher'))
        cal.extend(dict(case=case,rep=j,**dict(zip(STAT,values))) for j,values in enumerate(peaks))
        print(stamp(),'calibration',case,cut[-1],flush=True)
    threshold=np.max(cut,axis=0)
    save('calibration',cal)
    save('thresholds',[dict(zip(STAT,threshold))])
    del w
    w=World(te,m,scale,128,712090)
    rows=[]
    for case in CASES:
        rs=evaluate(w,m,case,threshold)
        rows+=rs
        save('trial_'+case,rs)
        print(stamp(),'scored',case,flush=True)
    save('summary',summarize(rows))
    print(stamp(),'complete',len(rows),flush=True)

if __name__=='__main__':
    marker=Path('results/summary.csv')
    if marker.exists():
        print('Existing results preserved. Run in a new directory for a fresh replication.')
        raise SystemExit(0)
    lock=Path('results/running.lock')
    with lock.open('x') as f:
        f.write(str(os.getpid())+' '+stamp())
    try:
        main()
    finally:
        lock.unlink(missing_ok=True)
