"""07H. Learn when to sample on visible histories. No world/event label in controller."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'probe7g'/'src'))
from schedule7g import *
from trial7g import both,scene,evaluate
import csv
H=128
D=32
CHOICES=['skip','now','later']
LEARNED=['gap','count','value']
BLOCK=['random','now','later','fresh']+LEARNED
ARMS=['joint','grid','map','fixed32','backoff','adapt']+BLOCK
BASE=['stable']+both('temp')+both('perm')+both('r100')
EXTRA=both('twice')+both('r60')
TRAIN=[851201,852201,853201]
TEST=[861401+1000*i for i in range(5)]
SHORT=['channel','prior_checks','first','pair_age','task_age','task_rate']
FULL=SHORT+['c0','c1','c2','normal','reverse','uncorrelated','abs_slope','slope2',
            'noise','normal2','uncorrelated2','p_normal','p_backward','p_independent']
NAMES=['return64','gain_now','gain_later']
def features(a,q,k,age,daily,counts,rate):
    b=a.dist[a.local[q]]
    group=b[:,2:].reshape(-1,2,5)[np.arange(len(q)),k]
    good=1-group.sum(1)
    reverse=group@LEVELS
    independent=1-good-reverse
    slope=good-reverse
    c=a.code[q]
    counter=counts[q,k]
    def recent(x):return np.log1p(x[q,k])
    return np.column_stack([k,recent(counts),counter==0,recent(age),recent(daily),rate[q,k],
             c==0,c==1,c==2,good,reverse,independent,np.abs(slope),slope**2,
             b[:,1],good**2,independent**2,k*good,k*reverse,k*independent])
def train(x,y):
    mu=x.mean(0)
    sd=x.std(0)
    sd=np.where(sd>1e-9,sd,1.)
    z=(x-mu)/sd
    coef=np.linalg.solve(z.T@z/len(z)+.03*np.eye(z.shape[1]),z.T@(y-y.mean(0))/len(z))
    raw=coef/sd[:,None]
    return np.vstack([y.mean(0)-mu@raw,raw])

def estimate(x,model):
    v=x[:,:len(model)-1]@model[1:]+model[0]
    v[:,0]=np.clip(v[:,0],0,1)
    return v
def decisions(x,models):
    pred=estimate(x,models['value'])
    count=estimate(x,models['count'])
    pick=lambda y:np.column_stack([np.zeros(len(y)),y[:,1:]]).argmax(1)
    return {'value':pick(pred),'count':pick(count),'gap':(pred[:,0]<.5).astype(int)}

class Policy(Retry):
    def __init__(self,tab,n,pols,models):
        super().__init__(tab,n,pols)
        self.models=models
        self.block=np.isin(self.p,BLOCK)
        self.random=self.p=='random'
        self.fresh=self.p=='fresh'
        self.firstcase=self.p=='now'
        self.rnd=np.flatnonzero(self.random)
        self.delay=self.p=='later'
        self.learn=np.isin(self.p,LEARNED)
        self.ready=np.zeros(len(self.p),int)
        self.target=np.zeros(len(self.p),int)
        self.pending=np.zeros(len(self.p),bool)
        self.daily=self.age.copy()
        self.counts=self.age.copy()
        self.rate=self.age.astype(float)
        self.records=[]
    def propose8(self,t,a,coin):
        audit,buy,add=super().propose(t,a)
        available=(audit<0)&(a.c<4)
        waiting=self.pending&(t<self.ready)&(t>=self.ready-H+D+1)
        due=waiting&available&self.high[self.target,a.code]
        self.pending&=~due&(t<self.ready)
        audit[due]=self.target[due]
        add[due]=True
        wished=self.healthy[a.mem[:,0],a.mem[:,1]]
        k=(wished-1)%2
        conflict=(wished>0)&((a.a==0)|(((a.a-1)%2)!=k))
        q=np.flatnonzero(self.block&(t>=self.ready)&available&conflict&self.high[k,a.code])
        branch=np.full(len(self.p),-1,int)
        if len(q):
            c=k[q]
            x=features(a,q,c,self.age,self.daily,self.counts,self.rate)
            idx=np.flatnonzero(self.learn[q])
            choice=(self.firstcase[q]|(self.fresh[q]&(self.counts[q,c]==0))).astype(int)
            choice[self.delay[q]]=2
            if len(idx):
                rule=decisions(x[idx],self.models)
                for key,y in rule.items():
                    ok=self.p[q[idx]]==key
                    choice[idx[ok]]=y[ok]
            u=np.flatnonzero(self.random[q])
            if len(u):
                r=q[u]
                j=r%len(coin)
                choice[u]=coin[j]
                # Pre-extra state. The simulator later reconstructs all branches from it.
                self.records.append((np.full(len(r),t),j,c[u],choice[u],x[u],
                                     a.b[r],a.h[r],a.dist[a.local[r]],a.code[r],a.first[r]))
            branch[q]=choice
            self.pending[q]=choice==2
            self.ready[q]=t+H
            self.target[q]=c
            direct=q[choice==1]
            audit[direct]=k[direct]
            add[direct]=True
        return audit,buy,add,branch
    def update8(self,t,a,extra,fb,add):
        k=(a.a-1)%2
        task=(a.c>=4)[:,None]&(k[:,None]==np.arange(2))
        self.daily=np.where(task,0,self.daily+1)
        self.rate=(31*self.rate+task)/32
        self.counts[task]=0
        r=np.flatnonzero(add)
        self.counts[r,a.audit[r]]+=1
        return super().update(t,a,extra,fb)

def roll(tab,mem,read,feedback,pols,models,seed):
    n=mem.shape[1]
    s=Policy(tab,n,pols,models)
    a=Joint(tab,s.base,n,gate(),shadows=False)
    j=np.tile(np.arange(n),len(pols))
    rng=np.random.default_rng(seed+1763)
    trace=np.empty((len(mem),len(j),15),np.int16)
    for t in range(len(mem)):
        act=a.request(mem[t,j])
        x=first_read(act,j,read[t])
        pick=a.select(x)
        audit,buy,add,branch=s.propose8(t,a,rng.integers(3,size=n))
        u=np.flatnonzero(audit>=0)
        y=np.full(len(j),MISS,int)
        y[u]=read[t,j[u],pick[u],audit[u]]
        d,ch,big,reset=s.update8(t,a,y,feedback[t,j,pick],add)
        trace[t]=np.column_stack([act,pick,audit,buy,add,s.age,a.reverse,x,d,ch,big,reset,branch,s.target])
    rec=tuple(np.concatenate(items) for items in zip(*s.records)) if s.records else ()
    return trace.reshape(len(mem),len(pols),n,-1),rec

