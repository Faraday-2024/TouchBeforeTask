"""07L online behavior. Counterfactual displacement is a separate offline control."""
from policy12 import *
ACTIVE=['auto','local','top','none','pair','ref','first','organic','random']
A_SEEDS=[1233001,1234001,1235001,1236001]
def proposals(tab,gain,pair,m,t,q,c,slot,random):
    k=pair.propose(tab,q,t,c,slot)
    b=np.where(k>=0,1,-1)
    v=value(q[:3*m],c[:3*m],gain)
    v[m:2*m,:,1:]=0
    v[2*m:3*m,:,[0,2]]=0
    available=np.flatnonzero(slot[:3*m])
    k[:4*m]=-1;b[:4*m]=-1
    if len(available):k[available],b[available]=decide(v[available])
    z=slice(4*m,5*m)
    b[z]=np.where(k[z]>=0,0,-1)
    off=6*m
    u=np.flatnonzero(pair.offer[off:off+m])+off
    k[u]=-1;b[u]=-1
    off=7*m
    u=np.flatnonzero((pair.offer&(pair.natural>0))[off:off+m])+off
    k[u]=-1;b[u]=-1
    b[8*m:]=np.where(k[8*m:]>=0,1+random,-1)
    return k,b
class Ledger:
    def __init__(self,m):
        self.names='regret task review ref1 ref2 ordinary slide press task0 task1 r10 r11 r20 r21 future now slow peak badpick zero last extraearly'.split()
        self.tot={name:np.zeros(m) for name in self.names}
    def observe(self,tab,t,w,ids,q,a,x,pick,k,b,rev,fb,like):
        tot=self.tot
        tot['regret']+=fb-w.y[t,ids].min(1)
        tot['task']+=a>0
        tot['review']+=k>=0
        tot['ref1']+=b==1
        tot['ref2']+=b==2
        tot['ordinary']+=b==0
        tot['slide']+=k==0
        tot['press']+=k==1
        for i,s in enumerate(['task','r1','r2']):
            for j in range(2):tot[s+str(j)]+=(k==j)&(b==i)
        tot['zero']+=like.sum(1)==0
        tot['peak']=np.maximum(tot['peak'],q[:,6])
        tot['now']+=((q[:,:2]-w.truth[t,ids])**2).sum(1)/T
        if t<T-32:tot['future']+=((q[:,4:6]-w.truth[t+32,ids])**2).sum(1)/(T-32)
        if t>=T-512:tot['slow']+=summary(q)/512
        if rev.any():
            sub=np.flatnonzero(rev)
            ca=normal_choice(tab.lib.m,w.mem[t,ids[sub]][None],a[sub][None],x[sub][None])[0]
            tot['badpick'][sub]+=(w.mode[t,ids[sub],(a[sub]-1)%2]!=2)&(pick[sub]!=ca)
        if t>=T-512:tot['last']+=(fb-w.y[t,ids].min(1)+PRICE*((k>=0).astype(float)+(a>0)))/512
        tot['extraearly']+=(k>=0)&(t>=w.cut[ids])&(t<w.cut[ids]+128)
    def finish(self,pols,w,offset):
        v=self.tot
        d=v.copy()
        d['regret']=v['regret']/T
        d['fee']=PRICE*(v['task']+v['review'])/T
        d['loss']=d['regret']+d['fee']
        d['ref']=v['ref1']+v['ref2']
        d['premium']=d['loss']+.04*d['ref']/T
        d['report']=v['peak']>.9
        d['mis']=v['badpick']>0
        d['right']=np.full(len(v['peak']),-1.)
        out=[]
        for pi,name in enumerate(pols):
            for ci,c in enumerate(w.names):
                j=pi*w.m+ci*w.n
                sl=slice(j,j+w.n)
                x=c.removeprefix('d_')
                if x in MAIN:
                    d['right'][sl]=half(v['slow'][sl] if x[1]=='s' else 1-v['slow'][sl])
                out.extend(record({k:u[sl] for k,u in d.items()},c,name,offset))
        return out
def act(tab,cal,w,seed,offset,planned=None):
    pols=ACTIVE if planned is None else ['yoked']
    m=w.m
    cnt=len(pols)*m
    mat=reference_matrix(cal)
    gain=table_values(tab,cal)
    slot=slots(tab)
    agent=Memory(tab,cnt)
    pair=Pair(cnt)
    ids=np.arange(cnt)%m
    journal=Ledger(cnt)
    chosen=np.full((T,m,2),-1,np.int8)
    rng=np.random.default_rng(seed+141)
    for t in range(T):
        q=agent.forecast()
        a,pick,c,x,rev,e=choice(tab,slot,q,w.mem[t,ids],w.r[t],ids)
        if planned is None:
            # All conditions share the same random choices for the random-surface baseline.
            coin=np.tile(rng.integers(0,2,w.n),len(w.names))
            k,b=proposals(tab,gain,pair,m,t,q,c,e,coin)
        else:
            k,b=planned[t].T
        chosen[t,:,0]=k[:m];chosen[t,:,1]=b[:m]
        assert not ((k>=0)&((a>0)|~e)).any()
        s,p,fb,extra=outcome(w,t,ids,a,pick,x,k,b)
        if planned is None:pair.observe(s,p,k)
        like=likelihood(tab,mat,c,s,p,fb,k,b,extra)
        journal.observe(tab,t,w,ids,q,a,x,pick,k,b,rev,fb,like)
        agent.update(like)
    np.testing.assert_allclose(agent.p.sum(1),1,rtol=0,atol=1.e-9)
    assert np.isfinite(agent.p).all()
    if planned is not None:np.testing.assert_array_equal(chosen,planned)
    return journal.finish(pols,w,offset),chosen
def reschedule(tab,w,plan,seed):
    available=slots(tab)[w.mem[...,0],w.mem[...,1]]
    assert not ((plan[...,0]>=0)&~available).any()
    rng=np.random.default_rng(seed+244)
    other=np.full_like(plan,-1)
    # Same permutation for all cases on a given physical sequence.
    for j in range(w.n):
        loc=np.flatnonzero(available[:,j])
        shuf=rng.permutation(loc)
        for i in range(j,w.m,w.n):
            assert np.array_equal(available[:,i],available[:,j])
            other[shuf,i]=plan[loc,i]
    for k,b in np.ndindex(2,3):
        count=lambda a:((a[...,0]==k)&(a[...,1]==b)).sum(0)
        assert np.array_equal(count(other),count(plan))
    return other
def run_actions(verify):
    tab,cal,raw,scale=setup()
    data=[]
    for run,seed in enumerate(A_SEEDS):
        print(clock(),'building',seed,flush=True)
        w=environment(tab,cal,raw,scale,32,seed,True)
        a,plan=act(tab,cal,w,seed,run*32)
        print(clock(),'online policies completed',seed,flush=True)
        b,_=act(tab,cal,w,seed,run*32,reschedule(tab,w,plan,seed))
        for x,y in zip(a[:w.m],b,strict=True):
            for field in ['rep','case','task0','task1','r10','r11','r20','r21']:
                assert x[field]==y[field]
        data+=a+b
        print(clock(),'matched budgets, records',len(data),flush=True)
    table('actions',data,verify)
if __name__=='__main__':run_once('actions',lambda:run_actions('--verify' in sys.argv))

