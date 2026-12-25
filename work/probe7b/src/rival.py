"""Separate binary toy, requested reverse-choice and UCB tests. Does not use any robot data."""
from pathlib import Path
import numpy as np
import csv,os
from datetime import datetime
T=3072
C=.04
SCENES=['mix','stable','reverse','independent','quality','combined']
WIN=[128,384,768]
GRID={'two':[.2,.6,1.2],'three':[.2,.6,1.2],'conditional':[0.,.1,.2]}

def save(f,rows):
    p=Path('results')/('toy_'+f+'.csv')
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf8') as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)

def exact():
    out=[]
    for label,neg in [('positive',.1),('independent',.5),('reverse',.9)]:
        # Complementary signs. High arm always has mean .5, across the three worlds.
        out.append(dict(example='complementary',case=label,forward=.5,reverse=neg,blind=(neg+.5)/2))
    for label,mu,beta in [('positive',.5,.25),('independent',.5,0.),('reverse',.5,-.25),('quality',.3,.25)]:
        f=r=base=0.
        for l in [1,-1]:
            for h in [1,-1]:
                f+=(mu+beta*(l if l==1 else h))/4
                r+=(mu+beta*(l if l==-1 else h))/4
                base+=(mu+beta*l)/4
        np.testing.assert_allclose([f,r,base],[mu+beta/2,mu-beta/2,mu])
        out.append(dict(example='independent_signs',case=label,forward=f,reverse=r,blind=base))
    save('mechanisms',out)

class Env:
    def __init__(self,n,seed):
        self.n=n
        rng=np.random.default_rng(seed)
        self.sign=rng.integers(0,2,(T,n,2),dtype=np.int8)*2-1
        self.noise=rng.random((T,n,2))
        self.blind=rng.integers(0,2,(T,n),dtype=np.int8)
        self.slots=np.arange(0,T,4)[:,None]+rng.integers(0,4,n)
        self.explore=rng.random((T//4,n))<.1
        self.line=np.zeros((T,n),np.int8)
        for j in range(n):
            for i,k in enumerate(rng.permutation([1,2,3])):
                length=rng.integers(480,781)
                start=128+960*i+rng.integers(0,961-length)
                self.line[start:start+length,j]=k
    def scene(self,name):
        self.name=name
        rev=(self.line==1)&(name in ['mix','reverse','combined'])
        ind=(self.line==2)&(name in ['mix','independent'])
        low=(self.line==3)&(name in ['mix','quality'])
        if name=='combined':low=rev
        p=np.where(low,.3,.5)[...,None]+np.where(rev,-.25,np.where(ind,0.,.25))[...,None]*self.sign
        y=(self.noise<p).astype(int)
        rr=np.arange(self.n)
        slots=self.slots
        self.left=self.sign[slots,rr,0]
        self.payprob=p[slots,rr]
        self.payobs=y[slots,rr]
        blind=np.take_along_axis(y,self.blind[...,None],axis=2)[...,0]
        self.blind_obs=blind[slots,rr]
        self.blind_prob=np.take_along_axis(p,self.blind[...,None],axis=2)[...,0]
        self.blind_total=blind.sum(0)
        # Only forced blind steps enter this prefix. Optional slots are filled
        # online from the realized action, never from a foregone outcome.
        blind[slots,rr]=0
        self.forced_cum=np.vstack([np.zeros(self.n,int),blind.cumsum(0)])
        self.event=rev if name!='quality' else low

def simulate(w,methods):
    n=w.n
    ids=np.tile(np.arange(n),len(methods))
    z=len(ids)
    names=np.repeat([p[0] for p in methods],n)
    windows=np.repeat([p[1] for p in methods],n)
    param=np.repeat([p[2] for p in methods],n)
    ucb=(names=='two')|(names=='three')
    cond=names=='conditional'
    three=names=='three'
    # Each paid slot stores pull and outcome counts by arm and the two left-arm signs.
    # Forced blind actions are distinct from optional blind outcomes.
    h=np.zeros((T//4+1,z,9),np.int32)
    reverse=np.zeros((T//4,z),bool)
    rr=np.arange(z)
    exp=w.blind_prob.sum(0)[ids].copy()
    actual=w.blind_total[ids].copy().astype(float)
    old=np.ones(z,int)
    for t in range(T//4):
        stop=w.slots[t,ids]
        start=np.maximum(0,stop-windows)
        # At t, all prior logged outcomes within each rolling window are available.
        past=h[t]-h[np.maximum(0,t-windows//4),rr]
        nf,nr,sf,sr,blind_at_slots,nhi,nlo,yhi,ylo=past.T
        nb=stop-start-nf-nr
        sb=w.forced_cum[stop,ids]-w.forced_cum[start,ids]+blind_at_slots
        assert np.all((sb>=0)&(sb<=nb))
        bonus=param*np.sqrt(np.log(np.maximum(stop-start,2)))
        def index(total,count):
            return np.where(count==0,1e6,total/np.maximum(1,count)+bonus/np.sqrt(np.maximum(1,count)))
        vf=index(sf,nf)-C
        vr=index(sr,nr)-C
        vb=index(sb,nb)
        arm=np.where(ucb&(vr>vf),2,1)
        arm=np.where(three&(vb>np.maximum(vf,vr)),0,arm)
        arm[names=='blind']=0
        if t%2:arm[names=='alternate']=2
        gap=(yhi+1)/(nhi+2)-(ylo+1)/(nlo+2)
        old=np.where(gap>param,1,np.where(gap < -param,2,old))
        arm[cond]=np.where(w.explore[t,ids],3-old,old)[cond]
        # The chosen operation determines whether the left sign is observed.
        paid=arm!=0
        reverse[t]=arm==2
        sign=np.where(paid,w.left[t,ids],0)
        goleft=((arm==1)&(sign==1))|((arm==2)&(sign==-1))
        selected=(~goleft).astype(int)
        obs=np.where(paid,w.payobs[t,ids,selected],w.blind_obs[t,ids])
        hi=(goleft&(sign==1))
        lo=(goleft&(sign==-1))
        h[t+1]=h[t]+np.column_stack([arm==1,arm==2,obs*(arm==1),obs*(arm==2),
                     obs*(~paid),hi,lo,obs*hi,obs*lo])
        actual+=paid*(obs-w.blind_obs[t,ids]-C)
        exp+=paid*(w.payprob[t,ids,selected]-w.blind_prob[stop,ids]-C)
    trials=[]
    start=w.event.argmax(0)[ids]
    possible=w.event.any(0)[ids]
    run=reverse[2:]&reverse[1:-1]&reverse[:-2]
    valid=(w.slots[:-2,ids]>=start)&(w.slots[2:,ids]<start+256)
    run&=valid
    delay=w.slots[run.argmax(0)+2,ids]-start+1
    for j in rr:
        k=int(ids[j])
        has=bool(run[:,j].any())
        total=int(h[-1,j,:2].sum())
        assert total<=T//4
        if names[j] not in ('blind','three'):assert total==T//4
        trials.append(dict(scene=w.name,method=names[j],window=windows[j],weight=param[j],rep=k,
            paid=total,reverse=int(h[-1,j,1]),net=exp[j]/T,real=actual[j]/T,
            found=int(has) if possible[j] else '',delay=int(delay[j]) if possible[j] and has else ''))
    return trials

def select(data,m):
    return [r for r in data if r['method']==m]
def a(rs,key):return np.array([float(r[key]) for r in rs])
def main():
    exact()
    w=Env(64,741101)
    w.scene('mix')
    methods=[(k,d,v) for k in GRID for d in WIN for v in GRID[k]]
    rows=simulate(w,methods)
    save('calibration',rows)
    selected=[('blind',128,0.),('forward',128,0.),('alternate',128,0.)]
    for name in GRID:
        valid=[(float(a(rows[i*64:(i+1)*64],'net').mean()),i) for i,c in enumerate(methods) if c[0]==name]
        selected.append(methods[max(valid,key=lambda t:t[0])[1]])
    print('Chosen by expected net',selected,flush=True)
    w=Env(256,743219)
    allrows=[]
    summary=[]
    pairs=[]
    boot=np.random.default_rng(743966).integers(0,w.n,(20000,w.n))
    for scene in SCENES:
        w.scene(scene)
        rs=simulate(w,selected)
        allrows+=rs
        for name,win,c in selected:
            group=select(rs,name)
            delays=[r['delay'] for r in group if r['delay']!='']
            summary.append(dict(scene=scene,method=name,window=win,weight=c,net=a(group,'net').mean(),
                real=a(group,'real').mean(),paid=a(group,'paid').mean(),reverse=a(group,'reverse').mean(),
                runs=len(delays) if group[0]['found']!='' else '',median_delay=np.median(delays) if delays else ''))
            if name=='conditional':continue
            focus=select(rs,'conditional')
            for key in ['net','real','found']:
                if group[0][key]=='':continue
                diff=a(focus,key)-a(group,key)
                lo,hi=np.quantile(diff[boot].mean(1),[.025,.975])
                pairs.append(dict(scene=scene,other=name,metric=key,advantage=diff.mean(),low=lo,high=hi))
        print(scene,'done',flush=True)
    save('results',allrows)
    save('summary',summary)
    save('pairs',pairs)

if __name__=='__main__':
    if Path('results/toy_pairs.csv').exists():raise SystemExit('Use separate output directory.')
    main()
