"""Data layout independent of the scores. Interpret no labels inside the memory writer."""
from pathlib import Path
import hashlib,csv
import numpy as np
SEEDS=[11,37,83]
MODELS=['residual','absolute','res_shuf','abs_shuf','recon','static','spatial','latent','rank','random']
FORECAST=['residual','absolute','res_shuf','abs_shuf','static','spatial']
def write(f,rows):
    with open(f,'x',newline='',encoding='utf8')as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def read(f):
    with open(f,encoding='utf8')as h:return list(csv.DictReader(h))
def meta():
    m=read('data/trials.csv')
    a=np.array([int(r['action']=='rotation')for r in m])
    y=np.array([r['content']for r in m])
    t=np.array([float(r['start'])for r in m])
    assert len(set(y))==5 and len(m)==len(set(t))==300 and a.sum()==150
    assert all(r['id']==str(i)for i,r in enumerate(m))
    return m,a,y,t
def splits(a,y):
    for i,c in enumerate(sorted(set(y))):
        for mode in range(3):
            tr=np.flatnonzero((y!=c)&((a==mode)|(mode==2)))
            hold=np.flatnonzero(y==c)
            assert len(hold)==60 and len(tr)==(120 if mode<2 else 240)
            assert not set(y[tr])&set(y[hold])
            yield 3*i+mode,mode,c,tr,hold
def groups(a,y,t):
    for f,mode,c,tr,hold in splits(a,y):
        for k in range(2):
            src=mode if mode!=2 else k
            s=tr[a[tr]==src]
            q=hold[a[hold]==k]
            q=q[np.argsort(t[q])]
            case='both' if mode==2 else 'same' if k==mode else 'new'
            assert len(s)==120 and len(q)==30 and np.all(np.diff(t[q])>0)
            yield dict(fold=f,case=case,content=c,source=src,action=k),s,q
def load():
    m=meta()[0]
    x=np.zeros((300,144,2944),'f')
    with np.load('data/real.npz',allow_pickle=False)as r:
        for i in range(300):
            x[i].ravel()[r['index'+str(i)]]=r['value'+str(i)]
            assert hashlib.sha256(x[i].astype('<f4',copy=False).tobytes()).hexdigest()==m[i]['touch_sha']
    return x
def pack(raw):
    # Lossless compaction modulo location for the permutation invariant architecture.
    b,l,c=raw.shape
    p=np.zeros((b*l,320),'f')
    rr,cc=np.nonzero(raw.reshape(b*l,c))
    n=np.bincount(rr,minlength=b*l)
    assert max(n)<=p.shape[1]
    off=np.cumsum(n)-n
    p[rr,np.arange(len(rr))-off[rr]]=raw.reshape(b*l,c)[rr,cc]
    p=p.reshape(b,l,-1)
    np.testing.assert_allclose(p.sum(2,dtype='d'),raw.sum(2,dtype='d'),rtol=1e-11,atol=1e-9)
    return p
def datakey(f,method,seed):return f'{f}.{method}.{seed}'
