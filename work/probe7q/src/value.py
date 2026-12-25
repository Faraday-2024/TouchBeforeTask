"""Two hidden states, optional noisy inspection, finite horizon.
An envelope is a maximum over executable policies' savings in U and R.
"""
import os
for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
import numpy as np
from pathlib import Path
import csv
H=32
C=1.5
ACC=.80
def write(name,rows):
    rows=list(rows)
    with Path('results',name+'.csv').open('x',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    print('saved',name,len(rows),flush=True)
def read(name):
    with Path('results',name+'.csv').open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def distribution(late):
    # Index 0 is the first period. H represents all right-censored outcomes.
    law=np.zeros(H+1)
    law[1:H]=(.75-late)*(5/6)**np.arange(H-1)/6
    law[20:28]+=late/8
    law[H]=1-law.sum()
    return law
def risks(law):
    return np.r_[law[1:H]/np.cumsum(law[::-1])[::-1][1:H],0.]
def step(p,h):return h+(1-h)*p
def update(p,y,accuracy=ACC):
    a=np.where(y,accuracy,1-accuracy)
    return p*a/(p*a+(1-p)*(1-a))
class Env:
    def __init__(self,rows):
        rows=np.asarray(rows,float).reshape(-1,2)
        slopes=rows[:,1]-rows[:,0]
        starts=[];u=[];s=[]
        for i in np.lexsort((rows[:,0],slopes)):
            a,b=float(rows[i,0]),float(slopes[i])
            while s:
                if b==s[-1]:
                    s.pop();u.pop();starts.pop()
                    continue
                cross=(u[-1]-a)/(b-s[-1])
                if cross<=starts[-1]:
                    s.pop();u.pop();starts.pop()
                else:break
            q=cross if s else 0.
            if q<1.:
                starts.append(q);s.append(b);u.append(a)
        self.x=np.array(starts)
        self.v=np.column_stack([u,np.add(u,s)])
    def chosen(self,p):
        return self.v[np.searchsorted(self.x,p,side='right')-1]
    def __call__(self,p):
        v=self.chosen(p)
        return (1-p)*v[...,0]+p*v[...,1]
    def plus(self,other):
        # The currently optimal pair of lines can only change at an existing break.
        xs=np.union1d(self.x,other.x)
        mid=(xs+np.r_[xs[1:],1.])/2
        return Env(self.chosen(mid)+other.chosen(mid))
    def future(self,h):
        return Env(self.v@np.array([[1.-h,0.],[h,1.]]))
    def information(self,c,acc):
        return Env(self.v*[1-acc,acc]).plus(Env(self.v*[acc,1-acc])).offset(-c)
    def offset(self,a):
        return Env(self.v+a)
    def either(self,other):
        return Env(np.vstack([self.v,other.v]))
zero=Env([[0,0]])
act=Env([[0,0],[-1,1]])
class Solver:
    def __init__(self,hazard,fee=C,acc=ACC):
        self.haz=np.asarray(hazard);self.fee=fee;self.acc=acc
        self.size=len(hazard);self.v=[]
        self.path={k:[] for k in ('full','roll','last')}
        no=last=full=zero
        for i,h in reversed(list(enumerate(self.haz))):
            wait=act.plus(full.future(h))
            pay=wait.information(fee,acc)
            no=act.plus(no.future(h))
            single=no.information(fee,acc)
            once=act.plus(last.future(h))
            for k,v in zip(self.path,[(wait,pay),(no,single),(once,single)]):self.path[k].append(v)
            full=wait.either(pay);last=once.either(single)
            self.v.append((no,last,full))
        self.v.reverse()
        for v in self.path.values():v.reverse()
    def delta(self,t,p,method):
        wait,pay=self.path[method][t]
        return pay(p)-wait(p)
    def info(self):
        return [float(v(0.)) for v in self.v[0]]
    def bounds(self,t,method):
        left,right=self.path[method][t]
        xs=np.unique(np.r_[left.x,right.x,1.])
        margin=right(xs)-left(xs)
        roots=[]
        for i in np.where((margin[:-1]>0)!=(margin[1:]>0))[0]:
            a,b=margin[i:i+2]
            roots.append(xs[i]+(xs[i+1]-xs[i])*a/(a-b))
        assert len(roots)%2==0
        return list(zip(roots[::2],roots[1::2]))
if __name__=='__main__':
    for m in [0,.375]:
        dp=Solver(risks(distribution(m)))
        print(m,dp.info(),max(len(v[-1].x) for v in dp.v))
        for i in [0,1,3,7,19,23,24,28,31]:print(i+1,[dp.bounds(i,k) for k in dp.path])
