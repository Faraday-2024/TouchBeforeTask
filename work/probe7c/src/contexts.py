"""07C. Sequential context selection, no event times or future contexts in the policy."""
from pathlib import Path
import os,sys,hashlib
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[var]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7b'/'src'))
from test_channels import World,T,MISS,PRICE,bank,W,setup,metrics,save,stamp,Model6,SuspicionAgent,NULL,TEST
from active import sense,pack
import numpy as np
CASES=TEST+['half_s','half_p']
METHODS=['sign','group']
POL=['first','random','value','placebo','half','weak']
ALL=['base']+POL
L=12
LIMIT=48
CAL=752471
HELD=753917

def worldcase(w,m,case):
    if case.startswith('half_'):
        a,k=setup(w,m,'iid_'+case[-1])
        donor=w.read[...,k].copy()
        b,l=setup(w,m,'rev_'+case[-1])
        assert np.array_equal(a,b) and k==l
        mask=np.random.default_rng(w.seed+684).random(donor.shape)<.5
        w.read[...,k][mask]=donor[mask]
        return a,k
    return setup(w,m,case)

class Params:
    def __init__(self,tr,scale,m):
        ids=np.tile(np.arange(len(tr)),48)
        raw=sense(tr[ids][:,[3,4,5,9,10]],np.random.default_rng(750811))
        z=pack(raw,m.bounds,1)
        y=(tr[ids][:,[6,8]]/scale).mean(1)
        self.score=np.zeros((2,4))
        for k,j in np.ndindex(2,4):
            ok=z[:,0]==j
            signal=np.sign(m.pred[k,j,z[ok,k+1]]-m.avg[j])
            outcome=np.sign(y[ok]-m.avg[j])
            self.score[k,j]=abs(np.mean(signal*outcome)-signal.mean()*outcome.mean())
        # Estimate the availability of each memory class on independent healthy training draws.
        w=World(tr,m,scale,16,750909)
        w.set_scene('stable')
        tape,_,_,_=log(m,w.obs[...,0],w.read,w.feedback,w.which,None,w.seed)
        free=(tape[...,1]==MISS)&(tape[...,2]==MISS)
        h=np.bincount(tape[...,0][free],minlength=4)
        self.freq=h/h.sum()
        self.cdf=self.freq.cumsum()
        self.cdf[-1]=1.
        self.high=np.argsort(np.argsort(self.score,axis=1,kind='stable'),axis=1,kind='stable')>=2
        self.stop=np.zeros((L,2))
        for r in range(1,L):
            self.stop[r]=np.maximum(self.score,self.stop[r-1,:,None])@self.freq

class Schedule:
    def __init__(self,p,n,seed):
        self.p=p
        self.remaining=np.zeros(n,int)
        self.opened=np.full(n,-LIMIT,int)
        self.subject=np.zeros(n,int)
        self.choice=np.zeros(n,int)
        self.rng=np.random.default_rng(seed+58301)
        self.seen=np.zeros((n,len(POL)),bool)
        self.blocks=np.zeros(n,int)
        self.expired=np.zeros(n,int)
        self.free=np.zeros(n,int)

    def advance(self,t,code,free,belief,coin):
        # Every strategy sees the same stream of genuine eligible opportunities.
        n=len(free)
        self.free+=free
        start=(self.remaining==0)&free&(t<=T-LIMIT)
        self.blocks+=start
        self.seen[start]=False
        self.remaining[start]=L
        self.opened[start]=t
        conf=belief[:,1:3]
        k=np.where(conf[:,0]==conf[:,1],coin,(conf[:,1]>conf[:,0]).astype(int))
        self.subject[start]=k[start]
        self.choice[start]=self.rng.integers(1,L+1,n)[start]
        s=self.subject
        opportunity=free&(self.remaining>0)
        r=np.maximum(self.remaining-1,0)
        pos=L-r
        v=self.p.score
        surrogate=np.searchsorted(self.p.cdf,self.rng.random(n),side='right')
        threshold=self.p.stop[r,s]
        buy=np.column_stack([pos==1,pos==self.choice,v[s,code]>=threshold,
             v[s,surrogate]>=threshold,self.p.high[s,code],~self.p.high[s,code]])
        buy=(buy|(r==0)[:,None])&opportunity[:,None]&~self.seen
        self.seen|=buy
        self.remaining-=opportunity
        finished=opportunity&(self.remaining==0)
        assert self.seen[finished].all()
        expiry=(t-self.opened==LIMIT-1)&(self.remaining>0)
        self.expired+=expiry
        self.remaining[expiry]=0
        return buy,s,pos,t-self.opened

def log(m,mem,read,feedback,coin,p,seed):
    # The base policy is common and never sees the supplemental read.
    n=mem.shape[1]
    ag=SuspicionAgent(m,n)
    j=ag.idx
    tape=np.full((T,n,10),MISS,np.int8)
    obs=np.empty((T,n))
    prior=np.empty((T,n,4))
    supplement=None
    if p is not None:
        sh=Schedule(p,n,seed)
        supplement=np.full((len(POL),T,n,4),-1,np.int8)
    for t in range(T):
        prior[t]=ag.b
        a=ag.request(mem[t])
        first=np.where(a>0,read[t,j,(a>2).astype(int),(a-1)%2],MISS)
        pick=ag.select(first)
        audit=ag.review()
        extra=np.where(audit>=0,read[t,j,pick,audit],MISS)
        s=np.where(audit==0,extra,np.where((ag.c>=4)&(ag.c<36),first,MISS))
        press=np.where(audit==1,extra,np.where(ag.c>=36,first,MISS))
        code=mem[t,j,pick]
        tape[t,:,:6]=np.column_stack([code,s,press,pick,a,audit])
        if p is not None:
            free=(s==MISS)&(press==MISS)&(audit<0)
            buy,chan,number,wait=sh.advance(t,code,free,ag.b,coin[t])
            r,g=np.nonzero(buy)
            # No reading until after the schedule has committed.
            supplement[g,t,r,0]=chan[r]
            supplement[g,t,r,1]=read[t,r,pick[r],chan[r]]
            supplement[g,t,r,2]=number[r]
            supplement[g,t,r,3]=wait[r]
        obs[t]=feedback[t,j,pick]
        ag.observe(audit,extra,obs[t])
    meta=None
    if p is not None:
        assert not sh.remaining.any()
        meta=(supplement,sh.blocks,sh.expired,sh.free)
    return tape,obs,prior,meta

def run(m,p,w,name,cal=False):
    start,target=worldcase(w,m,name)
    tape,obs,b,(supp,blocks,expired,free)=log(m,w.obs[...,0],w.read,w.feedback,w.which,p,w.seed)
    n=w.n
    rep=np.arange(n)
    if not expired.any():
        for c in range(2):
            counts=(supp[...,0]==c).sum(1)
            assert np.all(counts==counts[0])
    basefee=(tape[...,4]>0).sum(0)+(tape[...,5]>=0).sum(0)
    pick=tape[...,3]
    regret=(np.take_along_axis(w.y,pick[...,None],axis=2)[...,0]-w.y.min(2)).mean(0)
    delta=np.arange(T)[:,None]-start
    focus=(start>=0)&(delta>=0)&(delta<384)
    result=[]
    per=[]
    for ii,label in enumerate(ALL):
        if ii==0:
            chan=np.full((T,n),-1,dtype=np.int8)
            slots=wait=np.zeros((T,n),np.int8)
        else:
            chan,val,slots,wait=np.moveaxis(supp[ii-1],-1,0)
            tape[...,6]=np.where(chan<0,MISS,chan)
            tape[...,7]=np.where(chan<0,MISS,val)
        paid=chan>=0
        assert not np.any(paid&((tape[...,1]!=MISS)|(tape[...,2]!=MISS)))
        assert np.all((wait[paid]>=0)&(wait[paid]<LIMIT))
        count=paid.sum(0)
        assert ii==0 or np.all((blocks-count>=0)&(blocks-count<=expired))
        code=tape[...,0]
        value=p.score[np.maximum(chan,0),code]
        here=(chan==target)&focus&paid
        if not cal:
            stats=dict(blocks=blocks,expired=expired,free=free,extra=count,slide=(chan==0).sum(0),
                basefee=basefee,regret=regret,loss=regret+PRICE*(basefee+count)/T,
                slot=(slots*paid).sum(0),delay=(wait*paid).sum(0),v=(value*paid).sum(0),
                focus_count=here.sum(0),focus_v=(here*value).sum(0))
            stats.update({'m'+str(c):(here&(code==c)).sum(0) for c in range(4)})
            for j in rep:
                per.append(dict(case=name,policy=label,rep=j,**{k:v[j] for k,v in stats.items()}))
        for kind,metric,guess in metrics(m,tape,obs,b,'base' if ii==0 else 'coin'):
            if kind not in METHODS:continue
            if cal:
                peak=metric.max(0)
                result.extend(dict(case=name,policy=label,method=kind,rep=j,peak=peak[j]) for j in rep)
                continue
            for rule in ('own','common'):
                th=p.cuts[label,kind] if rule=='own' else p.common[kind]
                yes=metric>th
                when=yes.argmax(0)
                first=np.where(yes.any(0),when+W-1,T)
                found=np.where(first<T,guess[when,rep],-1)
                hit=(start>=0)&(first>=start)&(first<start+384)
                correct=hit&(found==target)
                for j in rep:
                    result.append(dict(case=name,policy=label,method=kind,threshold=rule,rep=j,
                        t0=start[j],target=target,first=first[j],guess=found[j],early=int(first[j]<start[j]),
                        hit=int(hit[j]),correct=int(correct[j]),alarm=int(first[j]<T)))
    return result,per

def main():
    assert hashlib.sha256(Path('results/bank.csv').read_bytes()).hexdigest()=='a0ecf4a7efa37eb4da656fe2b11e540c3f55ac3a0a531a2c35401ae0d8402401'
    tr,va,te,scale=bank()
    m=Model6(tr,scale,q=2)
    p=Params(tr,scale,m)
    save('train',[dict(channel=k,code=j,value=p.score[k,j],high=int(p.high[k,j]),freq=p.freq[j]) for k,j in np.ndindex(2,4)])
    save('wait',[dict(remaining=r+1,slide=p.stop[r,0],press=p.stop[r,1]) for r in range(L)])
    print(stamp(),'trained',p.score,p.freq,flush=True)
    w=World(va,m,scale,96,CAL)
    cal=[]
    for name in NULL:
        cal+=run(m,p,w,name,True)[0]
        print(stamp(),'validation',name,flush=True)
    save('calibration',cal)
    peaks={}
    for a in cal:
        peaks.setdefault((a['policy'],a['method']),{}).setdefault(a['case'],[]).append(a['peak'])
    p.cuts={k:max(np.quantile(v,.95,method='higher') for v in group.values()) for k,group in peaks.items()}
    p.common={k:max(p.cuts[label,k] for label in POL) for k in METHODS}
    save('thresholds',[dict(policy=k,method=j,own=v,common=p.common[j]) for (k,j),v in p.cuts.items()])
    del w
    w=World(te,m,scale,128,HELD)
    for name in CASES:
        data,fees=run(m,p,w,name)
        save('score_'+name,data)
        save('fees_'+name,fees)
        print(stamp(),name,len(data),'expired blocks',sum(v['expired'] for v in fees if v['policy']=='first'),flush=True)

if __name__=='__main__':
    if Path('results/score_half_p.csv').exists():raise SystemExit('Existing results protected.')
    lock=Path('results/run.lock')
    with lock.open('x') as f:f.write(str(os.getpid())+' '+stamp())
    try:main()
    finally:lock.unlink(missing_ok=True)
