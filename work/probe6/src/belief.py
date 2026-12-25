"""Inference and action rules. No environment, trial number or label input."""
import numpy as np
from active import PRICE,Model,sense,pack

HAZARD=1/768
N=256
Q=24
MISS=8
NOISE=.85

def transition(b):
    return b*(1-4*HAZARD/3)+HAZARD/3

class Model6:
    def __init__(self,tr,scale,q=Q):
        self.q=q
        m=Model(tr,scale,1)
        self.bounds=m.bounds
        self.avg=m.mean[0].mean(1)
        self.pred=np.stack([m.mean[j].mean(1).reshape(4,8) for j in (1,2)])
        self.pk=np.stack([m.count[j].reshape(4,8)/m.count[0][:,None] for j in (1,2)])
        self.pm=m.count[0]/m.count[0].sum()
        self.build_cost()
        self.build_likelihood(tr,scale)
        self.build_table()

    def build_cost(self):
        # Cost of observing k on object i, versus choosing object j.
        a=self.avg
        d=self.pred-a[None,:,None]
        guess=a[None,:,None,None]+d[:,:,:,None]*np.linspace(0.,1.,N+1)
        self.cost=PRICE+np.einsum('kivrj,kiv->kijr',
            np.minimum(guess[:,:,:,:,None],a),self.pk)
        f=0.
        for i,j in np.ndindex(4,4):
            c=np.minimum(self.cost[:,i,j],self.cost[:,j,i])
            f+=self.pm[i]*self.pm[j]*np.minimum(min(a[i],a[j]),np.minimum(c[0,:,None],c[1,None,:]))
        self.risk=f

    def build_likelihood(self,tr,scale):
        ix=np.tile(np.arange(len(tr)),48)
        x=sense(tr[ix][:,[3,4,5,9,10]],np.random.default_rng(4444))
        m,s,p=pack(x,self.bounds,1).T
        y=(tr[ix][:,[6,8]]/scale).mean(1)
        rng=np.random.default_rng(512390)
        self.edges=np.empty((4,7))
        self.like=np.zeros((4,9,9,8,4))
        for j in range(4):
            sub=m==j
            target=y[sub]
            bins=np.r_[target.min()-.06,np.quantile(target,np.arange(1,6)/6),target.max()+.06]
            self.edges[j]=bins
            x0=8*(s[sub]*8+p[sub])
            def hist(z):
                code=x0+np.searchsorted(bins,z)
                return np.bincount(code.ravel(),minlength=512).reshape(8,8,8)/code.size
            good=hist(target)
            noisy=hist(target+NOISE*rng.normal(size=(32,len(target))))
            bs=self.pk[0,j,:,None,None]*good.sum(axis=0,keepdims=True)
            bp=self.pk[1,j,None,:,None]*good.sum(axis=1,keepdims=True)
            floor=self.pk[0,j,:,None,None]*self.pk[1,j,None,:,None]/8
            # Robustness to finite calibration support. Preserve 1-channel marginals.
            joint=.975*np.stack([good,bs,bp,noisy],-1)+.025*floor[...,None]
            self.like[j,:8,:8]=joint
            self.like[j,8,:8]=joint.sum(0)
            self.like[j,:8,8]=joint.sum(1)
            self.like[j,8,8]=joint.sum((0,1))
            assert np.allclose(self.like[j,8,8].sum(0),1)
            for k in (0,1):
                assert np.allclose(joint.sum((1-k,2)),self.pk[k,j,:,None])
        self.conditional={}
        for c in range(68):
            j=c if c<4 else (c-4)%32//8
            t=(c-4)%8
            for k in (0,1):
                if c<4:
                    z=self.like[j,:8,8] if k==0 else self.like[j,8,:8]
                elif c<36 and k==1:
                    z=self.like[j,t,:8]
                elif c>=36 and k==0:
                    z=self.like[j,:8,t]
                else:
                    continue
                if z.sum()>0:
                    self.conditional[c,k]=z/z.sum((0,1))

    def expected(self,b):
        # Bilinear interpolation of one-step Bayes risk.
        r=np.clip((1-b[...,1:3])*N,0,N)
        i=np.minimum(r.astype(int),N-1)
        u,v=np.moveaxis(r-i,-1,0)
        x,y=np.moveaxis(i,-1,0)
        f=self.risk
        return (1-u)*((1-v)*f[x,y]+v*f[x,y+1])+u*((1-v)*f[x+1,y]+v*f[x+1,y+1])

    def benefits(self,b,z):
        def integrate(z):
            w=b[:,None,:]*z.reshape(-1,4)
            p=w.sum(-1)
            post=w/np.maximum(1e-30,p[...,None])
            loss=(p*self.expected(transition(post))).sum(1)
            entropy=-(w*np.log(np.maximum(post,1e-30))).sum((1,2))
            return np.stack([loss,entropy],1)
        # Compare to the free selected outcome. Only extra information counts.
        return integrate(z.sum(0))-integrate(z)

    def build_table(self):
        q=self.q
        a=np.array([(i,j,k) for i in range(q+1) for j in range(i,q+1) for k in range(j,q+1)])
        self.stride=np.array([(q+1)**2,q+1,1])
        ids=a@self.stride
        b=np.diff(a,axis=1,prepend=0,append=q)/q
        self.table=np.zeros(((q+1)**3,68,2,2))
        for (c,k),z in self.conditional.items():
            self.table[ids,c,k]=self.benefits(b,z)

    def values(self,b,c):
        # Tetrahedra in ordered cumulative probabilities. Equal fractional parts
        # increment the rightmost coordinate first to stay inside the simplex.
        v=np.clip(b[:,:3].cumsum(1)*self.q,0,self.q)
        base=np.minimum(v.astype(int),self.q-1)
        frac=v-base
        order=2-np.argsort(-frac[:,::-1],kind='stable')
        top=np.take_along_axis(frac,order,axis=1)
        w=-np.diff(top,axis=1,prepend=1.,append=0.)
        idx=(base@self.stride)[:,None]+np.cumsum(np.column_stack([np.zeros(len(b),int),self.stride[order]]),1)
        return np.einsum('ni,nijk->njk',w,self.table[idx,c[:,None]])

    def probe(self,b,m):
        i,j=m.T
        h=np.rint(N*(1-b[:,1:3])).astype(int)
        cost=self.cost
        return np.argmin([np.minimum(self.avg[i],self.avg[j]),cost[0,i,j,h[:,0]],cost[1,i,j,h[:,1]],
                          cost[0,j,i,h[:,0]],cost[1,j,i,h[:,1]]],axis=0)

    def choose(self,b,m,act,read):
        # Only the requested bin has been revealed. Revert to the other pad
        # if its unmeasured expected loss is smaller.
        who=(act>2).astype(int)
        k=(act-1)%2
        rc=np.arange(len(m))
        j=m[rc,who]
        base=self.avg[m]
        update=self.avg[j]+(1-b[rc,k+1])*(self.pred[k,j,read%8]-self.avg[j])
        base[rc,who]=np.where(act==0,self.avg[j],update)
        picked=np.argmin(base,1)
        code=m[rc,picked]
        seen=(who==picked)&(act!=0)
        context=np.where(seen,4+32*k+8*code+read,code)
        return picked,context

    def learn(self,b,code,s,p,feedback):
        bucket=(feedback[:,None]>=self.edges[code]).sum(1)
        post=b*self.like[code,s,p,bucket]
        p=post.sum(1,keepdims=True)
        # Off-support observations: no update besides the hazard.
        return transition(np.where(p>0,post/np.maximum(p,1e-30),b))
