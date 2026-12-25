"""07L. Calibration and the two streams of noisy reference contacts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7k'/'src'))
from continuation import *
from prefix import lattice,half
from active import sense,pack,bank,episodes
from learning import TYPE
from control import reflection
from evaluate import weights,ci
from worlds import table,record,run_once
from types import SimpleNamespace as NS

def js(p,q):
    mid=.5*(p+q)
    def kl(z):return (z*np.log(np.maximum(z,1e-30)/np.maximum(mid,1e-30))).sum(-1)
    return .5*(kl(p)+kl(q))
def readout(tr,ids,m,rng):
    return pack(sense(tr[ids][:,[3,4,5,9,10]],rng),m.bounds,1)
def calibration(tab):
    tr=bank()[0]
    m=tab.lib.m
    rng=np.random.default_rng(1201111)
    ref=np.zeros((2,2,2),int)
    likelihood=np.empty((2,2,3,8))
    hist=[]
    def one(ids,times):
        x=readout(tr,np.repeat(ids,times),m,rng)
        return x.reshape(len(ids),times,3)
    scan=one(np.arange(len(tr)),256)
    code=scan[:,:,0]
    head=np.eye(4)[code].mean(1)
    coarse=head.argmax(1)
    for k in range(2):
        conditional=m.pk[k]
        flip=np.stack([reflection(m,k,c) for c in range(4)])
        healthy=np.eye(8)[scan[:,:,k+1]].mean(1)
        average=healthy@np.arange(8)
        info=js(healthy,head@conditional)
        low=average<3.5
        winners=[int(np.argmax(np.where(ok,info,-1))) for ok in (low,~low)]
        for b,i in enumerate(sorted(winners,key=lambda i:-info[i])):
            change=np.abs(average-average[i])
            d=int(np.argmax(np.where(coarse==coarse[i],change,-1)))
            assert i!=d
            ref[k,b]=i,d
            x=one([i],8192)[0]
            p=np.eye(8)[x[:,1+k]].mean(0)
            unrelated=conditional[x[:,0]].mean(0)
            reverse=flip[x[:,0],x[:,k+1]].mean(0)
            mat=np.array([p,unrelated,reverse])
            np.testing.assert_allclose(mat.sum(1),1,atol=1e-12)
            likelihood[k,b]=.99*mat+.01/8
            hist.append(dict(channel=k,rank=b,index=i,substitute=d,mode=int(coarse[i]),
                mean=float(average[i]),changed=float(average[d]),screen=info[i],
                js=js(p,unrelated),reverse_js=js(p,reverse),**{s+str(t):q[t] for s,q in
                zip(('ok','bad','rev'),likelihood[k,b]) for t in range(8)}))
    return NS(objects=ref,lik=likelihood,hist=hist)

def table_values(tab,cal):
    m=tab.lib.m
    gain=np.zeros((2,6,257))
    gain[:,:4]=voi(tab)
    grid=np.linspace(0,1,257)
    for k in range(2):
        risk=[m.risk[:,-1],m.risk[-1,:]][k]
        for b in (0,1):
            g,d=cal.lik[k,b,:2]
            good=grid[:,None]*g
            pred=good+(1-grid[:,None])*d
            after=good/pred
            val=risk-(pred*np.interp(after,grid,risk)).sum(1)
            assert val.min()>-1e-11
            gain[k,b+4]=np.maximum(0,val)
    return gain

def reference_stream(tab,cal,raw,seed,n,stress):
    # Shared random numbers across speeds and agents, independent between contacts.
    m=tab.lib.m
    rng=np.random.default_rng(seed+917)
    tr=bank()[0]
    pool=pack(episodes(raw,60000,seed+2)[0],m.bounds,1)
    out=np.empty((T,n,2,2,1+int(stress),3),np.int8)
    for k,b,d in np.ndindex(2,2,1+int(stress)):
        obj=cal.objects[k,b,d]
        r=readout(tr,np.full(T*n,obj),m,rng)
        c=r[:,0]
        live=r[:,1+k]
        sampled=np.empty_like(live)
        for ix in range(4):
            chosen=c==ix
            sampled[chosen]=rng.choice(pool[pool[:,0]==ix,1+k],size=chosen.sum())
        cum=m.pk[k].cumsum(1)
        def mirror(x):
            u=np.clip(1-cum[c,x]+m.pk[k,c,x]*rng.random(len(c)),0,1)
            z=(u[:,None]>=cum[c]).sum(1)
            return np.minimum(7,z)
        out[:,:,k,b,d]=np.stack([live,mirror(sampled),mirror(live)],1).reshape(T,n,3)
    return out

# A request is (-1,-1) for no contact, (k,0) for a task probe, (k,1 or 2) for a reference.
SUB=['d_'+name for name in MAIN+['stable']]
CASES=CONDITIONS+SUB
def environment(tab,cal,raw,scale,n,seed,stress=True):
    base=CONDITIONS if stress else MAIN
    mem,r,y,h,cut=build(tab,raw,scale,n,seed,base)
    names=CASES if stress else MAIN
    idx=np.arange(len(names)*n)
    j=idx%n
    dup=idx>=len(base)*n
    ix=idx%(len(base)*n)
    rs=reference_stream(tab,cal,raw,seed,n,stress)
    # The evaluator alone constructs the responses. Never expose conditions or times to the actor.
    kind=h.astype(np.int8)
    if stress:kind[ :,base.index('rev')*n:(base.index('rev')+1)*n]*=2
    target=kind[:,ix]
    changed=(np.arange(T)[:,None]>=cut[ix])&dup
    def access(t,u,k,b):
        assert ((k>=0)&(k<2)&(b>=1)&(b<=2)).all()
        return rs[t,j[u],k,b-1,changed[t,u].astype(int),target[t,u,k]]
    return NS(mem=mem[:,ix],r=r[:,ix],y=y[:,ix],truth=h[:,ix],cut=cut[ix],
        names=names,n=n,m=len(ix),get=access,mode=target)
def setup():
    lib,_,raw,scale=load()
    tab=Tables(lib)
    cal=calibration(tab)
    return tab,cal,raw,scale
if __name__=='__main__':
    tab,cal,_,_=setup()
    table('calibration',cal.hist,'--verify' in sys.argv)
    v=table_values(tab,cal)
    print('Reference IDs and stress replacements',cal.objects)
    print('Max one-step gains for task codes 0..3 then both references',v.max(2))
    print('High codes',tab.lib.high,'Lag',LAG,'price',PRICE)
    print('slots',slots(tab))

