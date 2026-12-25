"""07F decision rules. Observes no world, state, event schedule or counterfactual outcomes."""
import os,sys
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7e'/'src'))
from weighted import Weighted,Tables,PRICE,MISS,LEVELS,np
from control import Controller
from belief import HAZARD

PREV=['old','value','sparse','grid','early']
DIRECT=['joint','map','three','ends','quiet']
ARMS=PREV+DIRECT
COUNTER=['joint','map','three','ends']
def label_for(action,pick_table,mem,tab):
    # Cost covariance uses all possible readings, not the realized or true hidden one.
    m=tab.lib.m
    r=np.arange(len(action))
    side=(action>2).astype(int)
    k=(action-1)%2
    c=mem[r,side]
    take=pick_table[:,:8]==side[:,None]
    deviation=m.pred[k,c]-m.avg[c,None]
    cov=(m.pk[k,c]*deviation*take).sum(1)
    return (action>0)&(cov>1e-10)

def response(tab,mem,A,B):
    # Column order: slide L, press L, slide R, press R.
    m=tab.lib.m
    n=len(A)
    i,j=mem.T
    k=np.array([0,1,0,1])
    l=np.array([0,0,1,1])
    c=mem[:,l]
    a=m.avg[c]
    other=a[:,::-1]
    pred=a[:,:,None]+A[:,k,None]*(m.pred[k,c]-a[:,:,None])+B[:,k,None]*tab.x[k,c,:8]
    cost=PRICE+(m.pk[k,c]*np.minimum(pred,other[:,:,None])).sum(2)
    loss=np.column_stack([np.minimum(m.avg[i],m.avg[j]),cost])
    action=loss.argmin(1)
    r=np.arange(n)
    side=(action>2).astype(int)
    v=pred[r,action-1]
    choose=np.empty((n,9),np.int8)
    choose[:,:8]=np.where(side[:,None]==0,v>m.avg[j,None],v<m.avg[i,None])
    choose[:,8]=m.avg[j]<m.avg[i]
    rev=label_for(action,choose,mem,tab)
    return action,choose,rev,loss

def weights(dist,h,kind):
    # A and B are joint masses. Remaining probability is independent of outcome.
    blocks=dist[:,2:].reshape(-1,2,5)
    A=1.-blocks.sum(2)
    B=blocks@LEVELS
    if 'ends' in kind:
        u=kind=='ends'
        A[u]=1.-h[u,1:3]-h[u,4:6]
        B[u]=h[u,4:6]
    if 'map' in kind:
        u=np.flatnonzero(kind=='map')
        peak=dist[u].argmax(1)
        ch=(peak-2)//5
        A[u]=1.
        B[u]=0.
        hit=peak>=2
        A[u[hit],ch[hit]]=0.
        B[u[hit],ch[hit]]=LEVELS[(peak[hit]-2)%5]
    if 'three' in kind:
        u=kind=='three'
        diff=A[u]-B[u]
        A[u]=diff>.5
        B[u]=diff<-.5
    return A,B

class Joint(Weighted):
    def __init__(self,tab,policies,n,cut,shadows=True):
        super().__init__(tab,policies,n,cut)
        self.direct=q=np.flatnonzero(np.isin(self.pols,DIRECT))
        self.isvalue[q]=self.pols[q]!='quiet'
        self.vec=v=np.flatnonzero(np.isin(self.pols,DIRECT+['grid','early']))
        self.local[:]=-1
        self.local[v]=np.arange(len(v))
        self.dist=np.tile(tab.initial,(len(v),1))
        self.oldgrid=np.flatnonzero(self.pols=='grid')
        self.with_shadow=shadows
        self.newlabels=self.pols[q]
        self.allrows=q
        self.kinds=self.newlabels
        if shadows:
            assert len(self.oldgrid)==n
            self.allrows=np.r_[q,np.tile(self.oldgrid,len(COUNTER))]
            self.kinds=np.r_[self.newlabels,np.repeat(COUNTER,n)]
        self.dist_index=self.local[self.allrows]
        assert (self.dist_index>=0).all()
    def compute(self):
        groups=self.dist[:,2:].reshape(-1,2,5)
        self.posterior=(groups@LEVELS)/groups.sum(-1)
        self.slope=self.posterior
    def request(self,mem):
        act=super().request(mem)
        r=self.allrows
        self.A,self.B=weights(self.dist[self.dist_index],self.h[r],self.kinds)
        a,lookup,back,self.predicted_cost=response(self.tab,mem[r],self.A,self.B)
        q=self.direct
        z=len(q)
        act[q]=a[:z]
        self.branches=lookup[:z]
        self.reverse=np.zeros(len(self.idx),bool)
        self.reverse[q]=back[:z]
        if self.with_shadow:
            self.shadow_actions=a[z:]
            self.shadow_picks=lookup[z:]
        # For older policies, use the same definition of reversal. Normal shrinkage
        # cannot have positive covariance with the cost under the healthy mapping.
        p=self.active
        if len(p):
            pick=self.tab.pick[self.mode[p],self.amount[p],mem[p,0],mem[p,1]]
            self.reverse[p]=label_for(act[p],pick,mem[p],self.tab)
        return act
    def select(self,reading):
        pick=super().select(reading)
        q=self.direct
        pick[q]=self.branches[np.arange(len(q)),reading[q]]
        self.code=code=self.mem[self.idx,pick]
        seen=(self.a>0)&((self.a>2)==pick)
        self.c=np.where(seen,4+32*((self.a-1)%2)+8*code+reading,code)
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
        Controller.observe(self,extra,fb)
        y=(obs[:,None]>=self.m.edges[j]).sum(1)
        w=self.dist*self.tab.mix[j,s,p,y]
        z=w.sum(1,keepdims=True)
        post=np.divide(w,z,out=self.dist.copy(),where=z>0)
        rate=6*HAZARD/5
        self.dist=post*(1-rate)+self.tab.reset*rate

