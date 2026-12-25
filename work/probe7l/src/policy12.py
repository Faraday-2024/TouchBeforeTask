"""07L. Decision code receives only the visible evidence and calibration models."""
from sources12 import *
def reference_matrix(cal):
    a=np.empty((2,2,8,6))
    for k,b in np.ndindex(2,2):
        g,p,z=cal.lik[k,b]
        a[k,b]=g[:,None]
        a[k,b,:,1+k]=p
        a[k,b,:,4+k]=z
    np.testing.assert_allclose(a.sum(2),1,atol=1e-12)
    return a
def summary(prob):
    slow=ratio(prob[:,6],prob[:,7])
    return slow
def likelihood(tab,mat,c,s,p,fb,rk,rb,rv):
    y=(fb[:,None]>=tab.lib.m.edges[c]).sum(1)
    v=tab.lib.like[c,s,p,y]
    use=np.flatnonzero(rb>0)
    if len(use):
        assert ((s[use]==MISS)&(p[use]==MISS)).all()
        # Only the selected bin of the chosen reference is visible. The unrelated
        # outcome of the task object is common to all hypotheses and cancels.
        v[use]=mat[rk[use],rb[use]-1,rv[use]]
    return v
def normalize(x,like):
    z=x*like
    d=z.sum(axis=1,keepdims=True)
    return np.divide(z,d,out=x.copy(),where=d>0)
class Memory:
    def __init__(self,tab,m):
        f=Filter(tab,m,['recent'])
        self.p=f.dist
        self.transition=f.matrix
        self.map=f.summary
    def forecast(self):
        return self.p@self.map
    def update(self,like):
        w=normalize(self.p,like[:,TYPE])
        self.p=w@self.transition
        block=self.p[:,5:].reshape(-1,2,2,4)
        mass=block.sum(2,keepdims=True)
        shift=(511/512)*mass+(1/512)*mass.mean(1,keepdims=True)
        block[:]=np.divide(block,mass,out=np.full_like(block,.5),where=mass>0)*shift
class Context:
    def __init__(self,m):
        self.trans,self.diff,init,self.idx,self.fixed,self.alt=lattice()
        self.p=np.tile(init,(m,1))
    def observe(self,t,like):
        if t>0:
            tr=self.trans+self.diff/(1793-t) if 1024<=t<=1792 else self.trans
            self.p=self.p@tr
        self.p=normalize(self.p,like[:,self.idx])
        return self.p@self.alt
class Pair:
    def __init__(self,m):
        self.r=np.arange(m)
        self.age=np.zeros((m,2),int)
        self.start=np.full(m,-300,int)
        self.pending=np.zeros(m,bool)
        self.target=np.zeros(m,int)
        self.firstcode=np.zeros(m,int)
        self.natural=np.zeros(m,int)
    def propose(self,tab,q,t,c,slot):
        who=q[:,10:12]
        k=who.argmax(1)
        first=slot&(t-self.start>=256)&(who[self.r,k]>.5)&(self.age[self.r,k]>=96)&tab.lib.high[k,c]
        self.pending[first]=True
        self.start[first]=t
        self.target[first]=k[first]
        self.firstcode[first]=c[first]
        self.natural[first]=0
        elapsed=t-self.start
        offer=self.pending&slot&(elapsed>=LAG)&(elapsed<=LAG+48)&(self.firstcode==c)
        self.pending[offer|(elapsed>LAG+48)]=False
        self.first=first
        self.offer=offer
        return np.where(first|offer,self.target,-1)
    def observe(self,s,p,k):
        got=np.column_stack([s!=MISS,p!=MISS])|(k[:,None]==np.arange(2))
        self.age=np.where(got,0,self.age+1)
        self.natural+=got[self.r,self.target]
        self.natural[self.first]=0

# Returns the estimated gain (before price) of all six actions.
def value(q,code,gains):
    h=np.divide(q[:,8:10],q[:,10:12],out=np.zeros_like(q[:,:2]),where=q[:,10:12]>0)
    assert (h<=64.000001).all()
    i=np.clip(np.rint(256*(1-q[:,:2])),0,256).astype(int)
    k=np.arange(2)[None,:]
    return h[:,:,None]*np.stack([gains[k,code[:,None],i],gains[k,4,i],gains[k,5,i]],axis=2)
def decide(v,price=PRICE):
    n=len(v)
    win=v.reshape(n,-1).argmax(1)
    ok=v.reshape(n,-1)[np.arange(n),win]>price
    return np.where(ok,win//3,-1),np.where(ok,win%3,-1)
def outcome(w,t,ids,a,pick,x,k,b):
    # Simulator supplies only purchased observations and the selected outcome.
    fb=w.y[t,ids,pick]
    task_k=np.where(b==0,k,-1)
    extra=shutter(w.r[t],ids,pick,task_k)
    s,p=direct(a,pick,x,task_k,extra)
    hit=np.flatnonzero(b>0)
    if len(hit):extra[hit]=w.get(t,ids[hit],k[hit],b[hit])
    assert np.array_equal(k>=0,b>=0) and np.array_equal(b>=0,extra!=MISS)
    return s,p,fb,extra
def choice(tab,slots_,q,codes,raw,ids):
    r=np.arange(len(q))
    a,branch,rev,e=task(tab,codes,q,slots_)
    x=first_read(a,ids,raw)
    pick=branch[r,x]
    c=codes[r,pick]
    return a,pick,c,x,rev,e

