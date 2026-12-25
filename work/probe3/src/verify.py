"""Numerical, combinatorial and alternative-decoder checks. Run from project root."""
from pathlib import Path
import csv
import itertools
import numpy as np
import probe
from study import (save, binary, data, sample, ranks, allocation, Scores, FAMILIES,
                   TASKS, NREP, quant)

MAIN=Path('results')
OUT=Path('checks')
OUT.mkdir(exist_ok=True)

def brute():
    # Exhaust all common binary partitions. Calculate conditional pair decisions directly.
    rng=np.random.default_rng(811)
    errors=[]
    for n in (4,6,9):
        for trial in range(12):
            y=rng.normal(size=(n,2))
            p=rng.dirichlet(np.ones(n))
            prior=rng.uniform()
            late,early,_=binary(y,p,prior)
            v=y[:,None,:]-y[None,:,:]
            w=p[:,None]*p[None,:]
            gain=[]
            for bits in itertools.product([0,1],repeat=n-1):
                code=np.array([0,*bits])
                direction=code[:,None]-code[None,:]
                gain.append(np.abs((v*(direction*w)[:,:,None]).sum((0,1)))/
                            (np.abs(v)*w[:,:,None]).sum((0,1)))
            gain=np.array(gain)*100
            prob=np.array([prior,1-prior])
            errors.append(max(abs((gain@prob).max()-late),abs(gain.max(0)@prob-early)))
    assert max(errors)<1e-9
    print('binary optimum checked on 36 grids. largest absolute error',max(errors))
    y=np.array([[0,0],[0,1],[1,0],[1,1]])
    assert np.allclose(binary(y,np.ones(4)/4)[:2],[50,100])

def diagnostics():
    arr=np.loadtxt(MAIN/'physics.csv',delimiter=',',skiprows=1)
    t=arr[arr[:,0]==1]
    metrics=[]
    for i,task in enumerate(TASKS):
        r=t[:,8+i].reshape(20,20)
        metrics.append(dict(task=task,minimum=r.min(),maximum=r.max(),
                            mu_share=r.mean(1).var()/r.var(),k_share=r.mean(0).var()/r.var(),
                            random_regret=np.abs(r.ravel()[:,None]-r.ravel()[None,:]).sum()/(2*400*399)))
    save(OUT/'physics_audit.csv',metrics)
    for q in metrics:
        assert q['mu_share' if q['task']!='press' else 'k_share']>.95
    # Original and refined integration share control update times.
    grid=probe.generate(OUT/'refined',20,substeps=2)
    assert np.array_equal(arr[:,:5],grid[:,:5])
    num=[]
    for i,task in enumerate(TASKS):
        u,v=arr[:,8+i],grid[:,8+i]
        num.append(dict(task=task,r=np.corrcoef(u,v)[0,1],mae=np.abs(u-v).mean(),
                        max_abs=np.abs(u-v).max(),range_normalized_mae=np.abs(u-v).mean()/np.ptp(u)))
    save(OUT/'refinement.csv',num)

def diagnostic_scores(path,noise):
    tr,y,te,yt=data(path)
    a,_=sample(tr,16,100,noise)
    u,_=sample(te,NREP,300,noise)
    r=ranks(u,a)
    s=Scores(yt)
    ys=np.tile(y,(16,1))
    # Extra controls learn arbitrary lookup tables on a single quantized cue or on two.
    ar=ranks(a,a)
    vectors={'friction':allocation(r,4,4),'equal':allocation(r,4,2)}
    for name,m in [('lookup_friction',4),('lookup_equal',2),('lookup_soft',0)]:
        def enc(q):
            return quant(q[:,0],m)*(1<<(4-m))+quant(q[:,1],4-m)
        c=enc(ar)
        table=np.stack([ys[c==i].mean(0) if np.any(c==i) else ys.mean(0) for i in range(16)])
        vectors[name]=table[enc(r)]
    rows=[]
    for name,p in vectors.items():
        for idx,z in enumerate(p.reshape(NREP,len(yt),3)):
            g=s.all(z)[:,0]
            for family,ts in FAMILIES.items():
                rows.append(dict(grid=path.name,noise=noise,method=name,family=family,rep=idx,
                                 gain=g[list(ts)].mean(),slip=g[0],other=g[ts[-1]]))
    return rows

def rescore():
    # Decoded losses from choose-left/choose-right events, independent of covariance formula.
    tr,y,te,yt=data(MAIN)
    h,_=sample(tr,16,100)
    a,_=sample(te,NREP,300)
    r=ranks(a,h)
    with (MAIN/'scores.csv').open() as f:
        scores=list(csv.DictReader(f))
    i,j=np.triu_indices(len(yt),1)
    checked=0
    for m,name in [(4,'friction'),(2,'equal')]:
        pred=allocation(r,4,m).reshape(NREP,len(yt),3)
        for v in scores:
            if v['bits']!='4' or v['method']!=name:
                continue
            t=TASKS.index(v['task'])
            p=pred[int(v['rep']),:,t]
            loss=-yt[:,t]
            l=np.where(p[i]>p[j],loss[i],np.where(p[i]<p[j],loss[j],(loss[i]+loss[j])/2))
            regret=(l-np.minimum(loss[i],loss[j])).mean()
            gain=100*(1-regret/(np.abs(loss[i]-loss[j]).mean()/2))
            assert abs(regret-float(v['regret']))<1e-9 and abs(gain-float(v['gain']))<1e-8
            checked+=1
    print('independent score checks',checked)
    assert checked==256

if __name__=='__main__':
    brute()
    rescore()
    diagnostics()
    rr=[]
    for path in (MAIN,OUT/'refined'):
        for noise in (0,1,3):
            rr+=diagnostic_scores(path,noise)
    save(OUT/'robustness.csv',rr)
    print('all checks passed')
