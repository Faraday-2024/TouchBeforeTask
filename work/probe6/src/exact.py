"""Information from an extra query, integrated over all outcomes and readings."""
import numpy as np
from belief import MISS,HAZARD
from active import PRICE

def sum_entropy(p):
    return -(p*np.log(np.maximum(1e-30,p))).sum(-1)

class Exact:
    def __init__(self,m,eight=False):
        self.m=m
        self.eight=eight
        # Indices are bit masks. 1 slide corrupt, 2 press corrupt, 4 extra noise.
        self.index=np.arange(8) if eight else np.array([0,1,2,4])
        self.n=len(self.index)
        self.prior=np.full(self.n,.03/(self.n-1))
        self.prior[0]=.97
        self.fault=((self.index[:,None]&np.array([1,2]))!=0).astype(float)
        if not eight:
            self.like=m.like
        else:
            self.like=np.zeros((4,9,9,8,8))
            for j in range(4):
                for mask in self.index:
                    a=m.like[j,:8,:8,:,3 if mask&4 else 0]
                    if mask&1:
                        a=m.pk[0,j,:,None,None]*a.sum(0,keepdims=True)
                    if mask&2:
                        a=m.pk[1,j,None,:,None]*a.sum(1,keepdims=True)
                    self.like[j,:8,:8,:,mask]=a
                    self.like[j,8,:8,:,mask]=a.sum(0)
                    self.like[j,:8,8,:,mask]=a.sum(1)
                    self.like[j,8,8,:,mask]=a.sum((0,1))
            np.testing.assert_allclose(self.like[...,self.index[[0,1,2,4]]],m.like,atol=1e-14)
        self.valid=np.zeros((68,2),bool)
        self.joint=np.zeros((68,2,self.n,64))
        self.out=np.zeros((68,2,self.n,8))
        self.ent=np.zeros((68,2,self.n))
        for c,k in m.conditional:
            j=c if c<4 else (c-4)%32//8
            t=(c-4)%8
            if c<4:
                z=self.like[j,:8,8] if k==0 else self.like[j,8,:8]
            elif c<36:
                z=self.like[j,t,:8]
            else:
                z=self.like[j,:8,t]
            z=z/z.sum((0,1))
            self.valid[c,k]=True
            self.joint[c,k]=z.reshape(-1,self.n).T
            self.out[c,k]=z.sum(0).T
            self.ent[c,k]=sum_entropy(self.joint[c,k])-sum_entropy(self.out[c,k])
        # Missing training support gives zero gain, never evidence for a fault.
        assert np.allclose(self.joint[self.valid].sum(2),1)

    def marginal(self,b):
        if not self.eight: return b
        # The task predictor uses only the two marginal failure probabilities.
        out=np.zeros((len(b),4))
        out[:,1:3]=b@self.fault
        return out

    def information(self,b,c):
        # I(H;R|Y,c) = H(R,Y|c)-H(Y|c)-E_H H(R|Y,H,c).
        joint=np.einsum('ij,ikjl->ikl',b,self.joint[c])
        out=np.einsum('ij,ikjl->ikl',b,self.out[c])
        return sum_entropy(joint)-sum_entropy(out)-np.einsum('ij,ikj->ik',b,self.ent[c])

    def exact_cost(self,b,c):
        assert not self.eight
        def risk(tape):
            w=b[:,None,None,:]*tape[c].transpose(0,1,3,2)
            p=w.sum(-1)
            r=w[...,1:3]/np.maximum(1e-30,p[...,None])
            # Only the 2 marginal probabilities are used in expected().
            temp=np.zeros_like(w)
            temp[...,1:3]=r*(1-4*HAZARD/3)+HAZARD/3
            return (p*self.m.expected(temp)).sum(-1)
        return risk(self.out)-risk(self.joint)

    def learn(self,b,code,s,p,fb):
        y=(fb[:,None]>=self.m.edges[code]).sum(1)
        w=b*self.like[code,s,p,y]
        z=w.sum(1,keepdims=True)
        post=np.where(z>0,w/np.maximum(1e-30,z),b)
        h=HAZARD/(self.n-1)
        return post*(1-self.n*h)+h

def decide(gain,c,weight):
    u=gain.copy()
    u[(c>=4)&(c<36),0]=-1.
    u[c>=36,1]=-1.
    k=u.argmax(1)
    offer=weight*u[np.arange(len(c)),k]
    return np.where(offer>PRICE,k,-1),offer
