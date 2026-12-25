"""07E. The controller is given initial codes, paid bins and chosen outcomes only."""
import os,sys
from pathlib import Path
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7d'/'src'))
from control import Controller,Library,HAZARD,fixed_policy,PRICE,MISS,np

ARMS=['old','naive','reuse','value','sparse','flat','ridge','grid','early']
NEW=['flat','ridge','grid','early']
EST=['grid','ridge','flat','ends']
LEVELS=np.linspace(0.,1.,5)

class Tables:
    def __init__(self,lib):
        m=lib.m
        self.lib=lib
        self.acts=np.empty((2,101,4,4),np.int8)
        self.pick=np.empty((2,101,4,4,9),np.int8)
        self.x=np.zeros((2,4,9))
        self.mix=np.zeros((4,9,9,8,12))
        self.mix[...,:2]=lib.like[...,[0,3]]
        self.initial=np.r_[.97,.006,np.full(10,.012/5)]
        self.reset=np.r_[1/6,1/6,np.full(10,1/15)]
        for k in range(2):
            self.x[k,:,:8]=lib.pred[k][k]-m.avg[:,None]
            self.mix[...,2+5*k:7+5*k]=(1-LEVELS)*lib.like[...,1+k,None]+LEVELS*lib.like[...,4+k,None]
            for i in range(101):
                p=m.pred.copy()
                p[k]=(1-i/100)*m.avg[:,None]+(i/100)*lib.pred[k][k]
                self.acts[k,i],self.pick[k,i]=fixed_policy(m,p)
            np.testing.assert_array_equal(self.acts[k,100],lib.actions[k])
            np.testing.assert_array_equal(self.pick[k,100],lib.picks[k])
        np.testing.assert_allclose(self.mix[:,8,8].sum(1),1,atol=1e-12)

class Weighted(Controller):
    def __init__(self,tab,policies,n,cut):
        super().__init__(tab.lib,policies,n,cut)
        self.tab=tab
        self.n=n
        self.ext=np.isin(self.pols,NEW)
        self.uses|=self.ext
        self.isvalue|=self.ext
        self.early=self.pols=='early'
        self.vec=v=np.flatnonzero(self.ext|(self.pols=='value'))
        self.local=np.full(len(self.idx),-1,int)
        self.local[v]=np.arange(len(v))
        self.dist=np.tile(tab.initial,(len(v),1))
        self.num=np.zeros((len(v),2))
        self.den=self.num.copy()
        self.rv=np.flatnonzero(self.pols=='ridge')
        self.gv=np.flatnonzero(np.isin(self.pols,['grid','early']))
        self.fv=np.flatnonzero(self.pols=='flat')
        self.shadow=self.local[self.pols=='value']

    def compute(self):
        u=self.dist[:,2:].reshape(-1,2,5)
        self.posterior=(u@LEVELS)/u.sum(-1)
        self.slope=np.clip((self.num+.5)/(self.den+1),0,1)
        b=self.h[self.pols=='value']
        self.est=np.stack([self.posterior[self.shadow],self.slope[self.shadow],
                          np.full((len(b),2),.70),b[:,4:]/(b[:,1:3]+b[:,4:])],axis=-1)

    def request(self,mem):
        last=self.mode
        a=super().request(mem)
        # Recompute the earlier gate using the same prior, before seeing any reading.
        ix=np.flatnonzero(self.early)
        d=self.h[ix,1:3]+self.h[ix,4:6]
        k=(d[:,1]>d[:,0]).astype(int)
        stay=(last[ix]>=0)&(d[np.arange(len(ix)),last[ix]]>.5)
        self.mode[ix]=np.where(d.max(1)>.9,k,np.where(stay,last[ix],-1))
        self.compute()
        self.amount=np.full(len(self.idx),100,np.int16)
        self.amount[self.fv]=70
        for r,estimate in [(self.rv,self.slope),(self.gv,self.posterior)]:
            self.amount[r]=np.rint(100*estimate[self.local[r],self.mode[r]]).astype(int)
        self.amount[self.mode<0]=-1
        self.active=q=np.flatnonzero(self.mode>=0)
        a[q]=self.tab.acts[self.mode[q],self.amount[q],mem[q,0],mem[q,1]]
        # The earlier gate may have overridden a parent activation.
        undo=ix[self.mode[ix]<0]
        if len(undo):
            a[undo]=self.m.probe(self.b[undo],mem[undo])
        return a

    def select(self,first):
        assert self.stage==1 and np.array_equal(first==MISS,self.a==0)
        self.first=first
        pick,_=self.m.choose(self.b,self.mem,self.a,first)
        q=self.active
        pick[q]=self.tab.pick[self.mode[q],self.amount[q],self.mem[q,0],self.mem[q,1],first[q]]
        self.code=code=self.mem[self.idx,pick]
        seen=(self.a>0)&((self.a>2)==pick)
        self.c=np.where(seen,4+32*((self.a-1)%2)+8*code+first,code)
        self.stage=2
        return pick

    def observe(self,extra,fb):
        v=self.vec
        r=self.audit[v]
        c=self.c[v]
        j=self.code[v]
        x=self.first[v]
        s=np.where(r==0,extra[v],np.where((c>=4)&(c<36),x,MISS))
        p=np.where(r==1,extra[v],np.where(c>=36,x,MISS))
        obs=fb[v]
        super().observe(extra,fb)
        y=(obs[:,None]>=self.m.edges[j]).sum(1)
        w=self.dist*self.tab.mix[j,s,p,y]
        z=w.sum(1,keepdims=True)
        post=np.divide(w,z,out=self.dist.copy(),where=z>0)
        rate=6*HAZARD/5
        self.dist=post*(1-rate)+self.tab.reset*rate
        active=(self.h[v,1:3]+self.h[v,4:6])>.5
        signal=np.column_stack([self.tab.x[0,j,s],self.tab.x[1,j,p]])
        self.num=active*(self.num*(255/256)+signal*(obs-self.m.avg[j])[:,None])
        self.den=active*(self.den*(255/256)+signal**2)

