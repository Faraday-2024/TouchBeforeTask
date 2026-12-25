"""Closed-loop policies for 07D. No world, fault type, payoff table or event times here."""
import os,sys
from pathlib import Path
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7c'/'src'))
from contexts import Params,Model6,MISS,PRICE
from exact import Exact,decide
from belief import HAZARD

POL=['old','naive','task','reuse','sparse','once','value']
ADAPT=POL[2:]
def reflection(m,k,c):
    p=m.pk[k,c]
    right=p.cumsum()
    left=right-p
    overlap=np.maximum(0,np.minimum((1-left)[:,None],right)-np.maximum((1-right)[:,None],left))
    np.testing.assert_allclose(overlap.sum(0),p,atol=1e-14)
    np.testing.assert_allclose(overlap.sum(1),p,atol=1e-14)
    return np.divide(overlap,p[:,None],out=np.zeros_like(overlap),where=p[:,None]>0)

def fixed_policy(m,pred):
    # Enumerate expected cost under the specified mapping for each initial pair.
    action=np.empty((4,4),int)
    decision=np.zeros((4,4,9),int)
    for i,j in np.ndindex(4,4):
        options=[min(m.avg[i],m.avg[j])]
        for x,y in ((i,j),(j,i)):
            options.extend([PRICE+m.pk[k,x]@np.minimum(pred[k,x],m.avg[y]) for k in range(2)])
        a=int(np.argmin(options))
        action[i,j]=a
        if a==0:
            decision[i,j,:]=int(m.avg[j]<m.avg[i])
        elif a<=2:
            decision[i,j,:8]=m.avg[j]<pred[a-1,i]
        else:
            decision[i,j,:8]=pred[a-3,j]<m.avg[i]
    return action,decision

def score_policy(m,policy,truth):
    action,decision=policy
    loss=0.
    for i,j in np.ndindex(4,4):
        a=action[i,j]
        if not a:
            cost=m.avg[(i,j)[decision[i,j,MISS]]]
        else:
            side=int(a>2)
            k=(a-1)%2
            measured,other=(j,i) if side else (i,j)
            cost=PRICE+m.pk[k,measured]@np.where(decision[i,j,:8]==side,
                                                 truth[k,measured],m.avg[other])
        loss+=cost*m.pm[i]*m.pm[j]
    return loss

class Library:
    def __init__(self,tr,scale):
        m=self.m=Model6(tr,scale,q=2)
        self.old=Exact(m)
        self.high=Params(tr,scale,m).high
        self.like=np.zeros((4,9,9,8,6))
        self.like[...,:4]=m.like
        self.penalty=np.empty((2,2))
        self.actions=np.empty((2,4,4),int)
        self.picks=np.empty((2,4,4,9),int)
        self.joint=np.empty((2,4,2,64))
        self.pred=[]
        self.risks=[]
        for k in range(2):
            flipped=m.pred.copy()
            for c in range(4):
                mat=reflection(m,k,c)
                p=m.pk[k,c]
                flipped[k,c]=np.divide((m.pred[k,c]*p)@mat,p,
                    out=np.full(8,m.avg[c]),where=p>0)
                good=m.like[c,:8,:8,:,0]
                x=np.einsum('ij,iab->jab',mat,good) if k==0 else np.einsum('ij,aib->ajb',mat,good)
                tab=self.like[c,:,:,:,k+4]
                tab[:8,:8]=x
                tab[MISS,:8]=x.sum(0)
                tab[:8,MISS]=x.sum(1)
                tab[MISS,MISS]=x.sum((0,1))
                np.testing.assert_allclose(tab[MISS,MISS],m.like[c,MISS,MISS,:,0],atol=1e-12)
                z=self.like[c,:8,MISS] if k==0 else self.like[c,MISS,:8]
                self.joint[k,c]=z.reshape(64,6)[:,[1+k,4+k]].T
                np.testing.assert_allclose(self.joint[k,c].sum(1),1,atol=1e-12)
            self.pred.append(flipped)
            broken=m.pred.copy()
            broken[k]=m.avg[:,None]
            switch=fixed_policy(m,flipped)
            self.actions[k],self.picks[k]=switch
            policies=[fixed_policy(m,broken),switch]
            risk=np.array([[score_policy(m,a,y) for a in policies] for y in [broken,flipped]])
            self.risks.append(risk)
            self.penalty[k]=risk[0,1]-risk[0,0],risk[1,0]-risk[1,1]
        assert (self.penalty>0).all()

    def value(self,b,k,code):
        ix=np.arange(len(k))
        p=np.column_stack([b[ix,k+1],b[ix,k+4]])
        stakes=p*self.penalty[k]
        after=(stakes[:,:,None]*self.joint[k,code]).min(1).sum(1)
        return stakes.min(1)-after

class Controller:
    """Each batch row is isolated. Only requested measurements enter select/observe."""
    def __init__(self,lib,policies,n,cut):
        self.lib=lib
        self.m=lib.m
        self.pols=np.repeat(policies,n)
        self.cut=cut
        self.idx=np.arange(len(self.pols))
        self.b=np.tile(lib.old.prior,(len(self.idx),1))
        self.h=np.tile([.97,.006,.006,.006,.006,.006],(len(self.idx),1))
        self.mode=np.full(len(self.idx),-1,int)
        self.last=np.full(len(self.idx),-1,int)
        self.spent=np.zeros(len(self.idx),bool)
        self.sparse=np.zeros(len(self.idx),bool)
        self.naive=self.pols=='naive'
        self.uses=np.isin(self.pols,ADAPT)
        self.reviews=self.pols!='task'
        self.slot=self.pols=='sparse'
        self.once=self.pols=='once'
        self.isvalue=self.pols=='value'
        self.horizon=64.
        self.clock=0
        self.stage=0

    def request(self,mem):
        assert self.stage==0
        self.mem=mem
        prob=self.h[:,4:]
        chan=(prob[:,1]>prob[:,0]).astype(int)
        peak=prob[self.idx,chan]
        self.peak=peak
        old=self.b[:,1:3]
        naive=(old[:,1]>old[:,0]).astype(int)
        channel=np.where(self.naive,naive,chan)
        enter=(self.naive&(old[self.idx,naive]>.9))|(self.uses&(peak>self.cut))
        stay=(self.mode>=0)&(np.where(self.naive,self.b[self.idx,self.mode+1],
                                              self.h[self.idx,self.mode+4])>.5)
        self.mode=np.where(enter,channel,np.where(stay,self.mode,-1))
        self.active=q=np.flatnonzero(self.mode>=0)
        a=self.m.probe(self.b,mem)
        a[q]=self.lib.actions[self.mode[q],mem[q,0],mem[q,1]]
        self.a=a
        self.stage=1
        return a

    def select(self,first):
        assert self.stage==1 and np.array_equal(first==MISS,self.a==0)
        self.first=first
        pick,c=self.m.choose(self.b,self.mem,self.a,first)
        q=self.active
        pick[q]=self.lib.picks[self.mode[q],self.mem[q,0],self.mem[q,1],first[q]]
        self.code=code=self.mem[self.idx,pick]
        seen=(self.a>0)&((self.a>2)==pick)
        self.c=np.where(seen,4+32*((self.a-1)%2)+8*code+first,code)
        self.stage=2
        return pick

    def review(self):
        assert self.stage==2
        # The original audit is nulled unless a sensor failure is the modal explanation.
        label=self.b.argmax(1)
        r=np.flatnonzero(((label==1)|(label==2))&self.reviews)
        prior=np.full(len(self.idx),-1,int)
        if r.size:
            gain=self.lib.old.information(self.b[r],self.c[r])
            prior[r]=decide(gain,self.c[r],2.)[0]
        free=(prior<0)&(self.c<4)
        prob=self.h[:,1:3]+self.h[:,4:6]
        k=(prob[:,1]>prob[:,0]).astype(int)
        suspicious=prob[self.idx,k]>.5
        self.last=np.where(suspicious,k,-1)
        self.spent&=self.last==self.previous if self.clock else False
        self.previous=self.last.copy()
        if self.clock%48==0:
            self.sparse[:]=False
        eligible=free&suspicious
        high=self.lib.high[k,self.code]
        buy=eligible&high&((self.slot&~self.sparse)|(self.once&~self.spent))
        u=np.flatnonzero(self.isvalue&eligible)
        if len(u):
            v=self.lib.value(self.h[u],k[u],self.code[u])
            buy[u]=v*self.horizon>PRICE
        self.spent|=buy
        self.sparse|=buy
        self.audit=np.where(buy,k,prior)
        self.bought=buy
        self.stage=3
        return self.audit,buy

    def observe(self,extra,fb):
        assert self.stage==3 and np.array_equal(extra==MISS,self.audit<0)
        assert not np.any(((self.audit==0)&(self.c>=4)&(self.c<36))|((self.audit==1)&(self.c>=36)))
        s=np.where(self.audit==0,extra,np.where((self.c>=4)&(self.c<36),self.first,MISS))
        p=np.where(self.audit==1,extra,np.where(self.c>=36,self.first,MISS))
        y=(fb[:,None]>=self.m.edges[self.code]).sum(1)
        like=self.lib.like[self.code,s,p,y]
        for belief,likelihood in ((self.b,like[:,:4]),(self.h,like)):
            w=belief*likelihood
            z=w.sum(1,keepdims=True)
            post=np.where(z>0,w/np.maximum(1e-30,z),belief)
            h=HAZARD/(belief.shape[1]-1)
            belief[:]=post*(1-belief.shape[1]*h)+h
        self.clock+=1
        self.stage=0
