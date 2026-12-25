"""Belief-state model and discounted audit policy. No latent state is used by online functions."""
import numpy as np
from active import Model, sense, pack, PRICE
H0=1/768
DISC=.99
NY=6
N=400

class Learner:
    def __init__(self,train,scale,n=N):
        self.n=n
        self.b=np.linspace(0,1,n+1)
        self.scale=scale
        mod=Model(train,scale,1)
        self.bounds=mod.bounds
        a=np.tile(np.arange(len(train)),48)
        x=sense(train[a][:,[3,4,5,9,10]],np.random.default_rng(4444))
        m,s,p=pack(x,self.bounds,1).T
        y=(train[a][:,[6,8]]/scale).mean(1)
        edge=np.array([np.quantile(y[m==i],np.arange(1,NY)/NY) for i in range(4)])
        self.edge=edge
        bin_y=(y[:,None]>=edge[m]).sum(1)
        self.p_mem=mod.count[0]/len(a)
        self.mu=mod.mean[0].mean(1)
        self.prob=np.stack([mod.count[j].reshape(4,8)/mod.count[0][:,None] for j in [1,2]])
        self.measured=np.stack([mod.mean[j].mean(1).reshape(4,8) for j in [1,2]])
        self.healthy=np.zeros((36,8,NY))
        self.broken=np.zeros_like(self.healthy)
        # Context = chosen memory, optionally also the press bin already observed on it.
        # Labels from withheld pads never enter this code.
        for i in range(36):
            k=i if i<4 else (i-4)//8
            ix=m==k
            if i>=4:
                ix=ix&(p==(i-4)%8)
            hist=np.bincount(s[ix]*NY+bin_y[ix],minlength=8*NY).reshape(8,NY)
            # A small independent component limits overconfidence in sparse cells.
            fy=(hist.sum(0)+.5)/(hist.sum()+NY*.5)
            bad=self.prob[0,k,:,None]*fy
            good=(hist+8*bad)/(hist.sum()+8)
            self.broken[i]=bad
            self.healthy[i]=.95*good+.05*bad
        self.lr=np.divide(self.healthy,self.broken,out=np.ones_like(self.broken),where=self.broken>0)
        assert np.allclose(self.healthy.sum((1,2)),1) and np.allclose(self.broken.sum((1,2)),1)
        self.business()

    def business(self):
        # Greedy task controller shared by all sensing schedules, with deterministic tie resolution.
        n=self.n+1
        self.act=np.zeros((n,4,4),int)
        self.pick=np.zeros((n,4,4,8),int)
        self.now=np.zeros(n)
        self.eligible=np.zeros((n,36))
        self.free=np.zeros((n,4,8))
        self.contact=np.zeros(n)
        for i,j in np.ndindex(4,4):
            mass=self.p_mem[i]*self.p_mem[j]
            best=np.full(n,min(self.mu[i],self.mu[j]))
            act=self.act[:,i,j]
            self.pick[:,i,j]=int(self.mu[j]<self.mu[i])
            for u in range(4):
                side,kind=divmod(u,2)
                m,other=(i,j) if side==0 else (j,i)
                weight=self.b[:,None] if kind==0 else np.ones((n,1))
                m1=self.mu[m]+weight*(self.measured[kind,m]-self.mu[m])
                cost=np.minimum(m1,self.mu[other])@self.prob[kind,m]+PRICE
                take=cost<best-1e-10
                act[take]=u+1
                best[take]=cost[take]
                self.pick[take,i,j]=np.where(m1[take]<=self.mu[other],side,1-side)
            self.now+=mass*best
            self.contact+=mass*(act>0)
            dest=self.pick[:,i,j]
            for k in range(5):
                mask=np.where(act==k)[0]
                if not len(mask):
                    continue
                if not k:
                    self.eligible[mask,(i,j)[dest[mask[0],0]]]+=mass
                    continue
                side,kind=divmod(k-1,2)
                m,other=(i,j) if side==0 else (j,i)
                for d,pr in enumerate(self.prob[kind,m]):
                    chosen=dest[mask,d]==side
                    self.eligible[mask[~chosen],other]+=mass*pr
                    if kind==1:
                        self.eligible[mask[chosen],4+m*8+d]+=mass*pr
                    else:
                        self.free[mask[chosen],m,d]+=mass*pr
        assert np.allclose(self.eligible.sum(1)+self.free.sum((1,2)),1)

    def kernel(self,good,bad,h):
        # Interpolate the next belief, rather than rounding a small hazard to zero.
        health=self.b[:,None]*good.ravel()
        joint=health+(1-self.b[:,None])*bad.ravel()
        prob=health/np.maximum(joint,1.e-90)
        slot=np.clip((h+(1-2*h)*prob)*self.n,0,self.n)
        low=np.minimum(slot.astype(int),self.n-1)
        f=slot-low
        key=np.arange(self.n+1)[:,None]*(self.n+1)+low
        def apply(k,w):
            return np.bincount(k.ravel(),weights=w.ravel(),minlength=(self.n+1)**2).reshape(self.n+1,-1)
        return apply(key,joint*(1-f))+apply(key+1,joint*f)

    def kernels(self,h):
        stay=self.kernel(np.ones(1),np.ones(1),h)
        pay=np.stack([self.kernel(g,b,h) for g,b in zip(self.healthy,self.broken)])
        natural=np.zeros_like(stay)
        for k,d in np.ndindex(4,8):
            g=self.healthy[k,d];b=self.broken[k,d]
            if b.sum()>0:
                assert np.isclose(g.sum(),b.sum())
                natural+=self.free[:,k,d,None]*self.kernel(g/g.sum(),b/b.sum(),h)
        assert np.allclose(natural.sum(1)+self.eligible.sum(1),1)
        assert np.allclose(pay.sum(2),1) and np.allclose(stay.sum(1),1)
        return stay,pay,natural

    def solve(self,h=H0,charge=PRICE,disc=DISC,kernels=None):
        stay,pay,natural=self.kernels(h) if kernels is None else kernels
        # Center the value function by a common scalar, which cancels in the comparison.
        v=np.zeros(len(self.b))
        for it in range(3000):
            skip=disc*(stay@v)
            check=disc*(pay@v).T+charge
            val=self.now+disc*(natural@v)+(self.eligible*np.minimum(skip[:,None],check)).sum(1)
            val-=val[-1]
            diff=np.abs(val-v).max()
            v=val
            if diff<1.e-9:
                break
        assert diff<1.e-8
        net=(disc*stay@v)[:,None]-(disc*(pay@v)).T-charge
        print('plan',self.n,round(h,7),charge,disc,'iterations',it+1,'residual',diff,flush=True)
        return net

def feedback(model,b,context,slide,observed,seen,h):
    # -1 means unavailable. Only selected outcomes with paired slide readings inform the state.
    ix=np.flatnonzero(seen)
    post=b.copy()
    if len(ix):
        c=context[ix]
        m=np.where(c<4,c,(c-4)//8)
        y=(observed[ix,None]>=model.edge[m]).sum(1)
        ratio=model.lr[c,slide[ix],y]
        post[ix]=b[ix]*ratio/(1-b[ix]+b[ix]*ratio)
    return h+(1-2*h)*post
