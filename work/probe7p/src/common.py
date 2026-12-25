import csv,math,hashlib,os,sys
from pathlib import Path
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[n]='1'
import numpy as np
def read(name):
    with Path('results',name+'.csv').open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(name,data):
    with Path('results',name+'.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print('saved',name,len(data),flush=True)
def weights(n,seed):
    return np.random.default_rng(seed).multinomial(n,np.ones(n)/n,20000).astype('f8')/n
def stats(diff,W):
    x=W@diff
    a,b=np.quantile(x,[.025,.975])
    return dict(gain=diff.mean(),low=a,high=b)
def pack(data,keys,names,N):
    bags={}
    for r in data:
        k=tuple(r[s] for s in keys)
        if k not in bags:bags[k]=np.full((N,len(names)),np.nan)
        a=bags[k]
        i=int(r['rep'])
        assert np.isnan(a[i,0])
        a[i]=[float(r[f])for f in names]
    assert all(np.isfinite(v).all() for v in bags.values())
    return bags
def table(bags,fields,indices):
    return [dict(**dict(zip(indices,k)),**dict(zip(fields,v.mean(0)))) for k,v in bags.items()]
def calib():
    assert hashlib.sha256(Path('results/calibration.csv').read_bytes()).hexdigest()=='cb30e161b71e3cb129817fc73beec93cee02f2d8dbb3098a7a9ca8d70b5c0953'
    x=np.array([[[float(r[t+str(j)]) for j in range(8)] for t in ('ok','bad')] for r in read('calibration')])
    np.testing.assert_allclose(x.sum(2),1.,rtol=0,atol=1e-12)
    f,t=(x*(x[:,1]>x[:,0])[:,None]).sum(2).mean(0)
    return np.array([f+(t-f)*z for z in [.4,.72]])
def pmf(p,n=8):
    return np.array([math.comb(n,x)*p**x*(1-p)**(n-x) for x in range(n+1)])
