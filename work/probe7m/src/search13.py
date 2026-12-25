"""Generic single-split residual model. No mechanism names, field ids, simulator states or test records."""
from core13 import *
PROB=flag(BASE[:,None]+BINS)
OLD=flag(BASE)
H0=hb(OLD)
DH=hb(PROB)-H0[:,None]
LIK=np.stack([(1-PROB)/(1-OLD[:,None]),PROB/OLD[:,None]],axis=1)
AA=np.arange(8)
class Search:
    def __init__(self,m):
        self.m=m; self.i=np.arange(m)
        self.j=self.i[:,None]
        self.p=np.broadcast_to(PRIOR,(m,4,8,2,3,5)).copy()
        self.w=np.full((m,4,8,2),1./64)
        self.mu=np.zeros((m,4,8,2,3))
        self.dh=np.broadcast_to((DH@PRIOR)[None,:,None,None,None],self.mu.shape).copy()
        self.maxbf=np.ones(m)
        self.bf=np.ones(m)
        self.first=np.full(m,-1,int)
    def update(self,t,x,c,r,y):
        loc=np.flatnonzero(y>=0)
        if not len(loc):return
        l=loc[:,None]
        feat=(l,c[l],AA,x[l,AA])
        idx=feat+(r[l],)
        v=self.p[idx]*LIK[c[loc],y[loc]][:,None,:]
        q=v.sum(-1)
        self.w[feat]*=q
        v/=q[:,:,None]
        self.p[idx]=v
        self.mu[idx]=v@BINS
        self.dh[idx]=np.einsum('ijk,ik->ij',v,DH[c[loc]])
        self.bf=self.w.sum(axis=(1,2,3))
        self.maxbf=np.maximum(self.maxbf,self.bf)
        self.first[(self.first<0)&(self.bf>=20)]=t+1
    def forecast(self,x,c,r):
        feat=(self.j,c[:,None],AA,x)
        delta=(self.w[feat]*self.mu[feat+(r[:,None],)]).sum(1)/(1+self.bf)
        return flag(BASE[c]+delta)
    def top(self):
        best=self.w.reshape(self.m,-1).argmax(1)
        c,j,b=best//16,(best//2)%8,best%2
        ix=(self.i,c,j,b)
        return c,j,b,self.mu[ix],self.w[ix]/(1+self.bf)
    def terminal(self):
        c,j,b,theta,cred=self.top()
        z=self.p[self.i,c,j,b]
        cls=np.stack([z[:,:,:2].sum(2),z[:,:,2],z[:,:,3:].sum(2)],2)
        return (self.bf<.05)|((cred>.95)&(cls.max(2).min(1)>.90))
    def predict(self,x):
        # All alternatives are marginalized; test covariates only enter at score time.
        z=self.w[...,None]*self.mu/(1+self.bf[:,None,None,None,None])
        origin=z[:,:,:,0].sum(2)
        return origin[:,None]+np.einsum('nkj,ncjr->nkcr',x,z[:,:,:,1]-z[:,:,:,0])
    def information(self,x,opt='active'):
        w=self.w/(1+self.bf[:,None,None,None])
        # Each candidate design differs from the unmodified setting in at most one bit.
        def mix(v):
            z=w[...,None]*v
            a=z[:,:,:,0]
            b=z[:,:,:,1]-a
            base=a.sum(2)+np.einsum('nj,ncjr->ncr',x,b)
            if opt=='tied':return base[:,:,None]
            dd=b*(1-2*x[:,None,:,None])
            return np.concatenate([dd+base[:,:,None],base[:,:,None]],axis=2)
        mean=flag(BASE[None,:,None,None]+mix(self.mu))
        gains=hb(mean)-H0[None,:,None,None]-mix(self.dh)
        gains[:,:,:,0]*=.5
        if opt=='routine':gains[:,:,:,1:]=-np.inf
        return gains
    def propose(self,x,rule,random):
        gains=self.information(x,rule)
        if rule=='tied':
            val=gains[:,:,0].reshape(self.m,-1)
            best=(val+1.e-14*random[:,:12]).argmax(1)
            return best//3,best%3,np.full(self.m,8)
        score=gains.reshape(self.m,-1)
        iv=(score+1.e-14*random).argmax(1)
        return iv//27,iv%3,(iv//3)%9
class Sparse:
    # Standardized residual screening with pseudo-observations at the old mean.
    def __init__(self,m):
        self.m=m
        self.i=np.arange(m)
        self.n=np.zeros((m,4,8,2,3))
        self.s=self.n.copy()
    def update(self,t,x,c,r,y):
        valid=np.flatnonzero(y>=0)[:,None]
        idx=valid,c[valid],AA,x[valid,AA],r[valid]
        self.n[idx]+=1.
        self.s[idx]+=y[valid]-OLD[c[valid]]
    def top(self):
        scores=(self.s**2/(self.n+4)).sum(-1)/(OLD*(1-OLD))[None,:,None,None]
        pick=scores.reshape(self.m,-1).argmax(1)
        c,j,b=pick//16,(pick%16)//2,pick%2
        key=self.i,c,j,b
        delta=np.clip(self.s[key]/(SLOPE*(self.n[key]+4)),-.4,.4)
        return c,j,b,delta,np.full(self.m,-1.)
    def predict(self,x):
        c,j,b,d,_=self.top()
        active=(x[self.i,:,j]==b[:,None])
        return (active[:,:,None,None]*(np.arange(4)==c[:,None])[:,None,:,None])*d[:,None,None,:]

