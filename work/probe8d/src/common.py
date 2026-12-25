"""The only keys of the record manifest used within the training split are action and (only for weak) grouping."""
from pathlib import Path
import itertools, csv, numpy as np, hashlib
seeds=[19,41,73]
trained=['future','recon','shuffle','delta','delta_shuffle','pre','latent','rank','weak','random']
simple=['pca','pre_pca','total','full','blank']
def meta():
    rows=list(csv.DictReader(open('data/trials.csv')))
    assert len(rows)==300 and len(set(r['touch_sha'] for r in rows))==300
    assert all(i==int(r['id']) for i,r in enumerate(rows))
    y=np.array([r['content'] for r in rows])
    a=np.array([['vertical','rotation'].index(r['action']) for r in rows])
    c=sorted(set(y))
    assert len(c)==5 and all(((y==s)&(a==k)).sum()==30 for s in c for k in (0,1))
    return rows,y,a,c
def split(y,a,c):
    for f,(s,t)in enumerate(itertools.combinations(c,2)):
        te=np.flatnonzero((y==s)|(y==t))
        tr=np.flatnonzero((y!=s)&(y!=t))
        assert len(tr)==180 and len(te)==120 and not set(y[tr])&set(y[te])
        assert a[tr].sum()==90 and a[te].sum()==60
        yield f,s,t,tr,te
def loadx():
    x=np.zeros((300,144,2944),'f')
    with np.load('data/real.npz',allow_pickle=False)as r:
        for i,row in enumerate(meta()[0]):
            x[i].ravel()[r['index'+str(i)]]=r['value'+str(i)]
            assert hashlib.sha256(x[i].tobytes()).hexdigest()==row['touch_sha']
    assert np.isfinite(x).all()
    return x
def outcome():
    with np.load('data/real.npz',allow_pickle=False)as r:
        j=np.stack([r['joint'+str(i)][80:,2,:]for i in range(300)]).astype('d')
    assert j.shape==(300,64,7)
    return np.sqrt(np.mean(np.square(j-j.mean(1,keepdims=True)),axis=(1,2)))
def standardize(z,tr,a):
    z=z.astype('d')
    mu=np.array([z[tr[a[tr]==k]].mean(0)for k in (0,1)])
    cent=z-mu[a]
    return cent/np.maximum(cent[tr].std(0),1e-6)
def distance(x,y):
    return np.maximum(0,(x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T)
def savecsv(path,rows):
    with open(path,'x',newline='')as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
