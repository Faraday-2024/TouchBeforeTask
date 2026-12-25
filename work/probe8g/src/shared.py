from pathlib import Path
from collections import defaultdict
import numpy as np,csv,itertools,hashlib
def save(path,rows):
    with open(path,'x',newline='',encoding='utf8')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def read(path):
    with open(path,encoding='utf8')as f:return list(csv.DictReader(f))
def meta():
    rows=read('data/trials.csv')
    assert len(rows)==len(set(r['sha256']for r in rows))==480 and all(int(r['id'])==i for i,r in enumerate(rows))
    surfaces=sorted(set(r['surface']for r in rows))
    acts=sorted(set(r['action']for r in rows))
    mass=sorted(set(int(r['mass'])for r in rows));dyn=['low','medium','high','max']
    assert len(surfaces)==5 and len(acts)==4 and len(mass)==6
    grid=np.full((5,4,24),-1,dtype=int)
    for i,r in enumerate(rows):
        pos=(surfaces.index(r['surface']),acts.index(r['action']),mass.index(int(r['mass']))*4+dyn.index(r['dyn']))
        assert grid[pos]==-1
        grid[pos]=i
    assert np.array_equal(np.sort(grid.flatten()),np.arange(480))
    return rows,surfaces,acts,grid
def data():
    rows=meta()[0]
    with np.load('data/real.npz',allow_pickle=False)as z:
        w=z['wrench'];s=z['suction'];idx=z['index']
    assert w.shape==(480,128,6) and s.shape==idx.shape==(480,128)
    for i,r in enumerate(rows):
        assert hashlib.sha256(w[i].tobytes()).hexdigest()==r['wsha']
        assert hashlib.sha256(s[i].tobytes()).hexdigest()==r['ssha']
        n=int(r['samples']);a=n//20
        assert np.array_equal(idx[i],np.rint(np.linspace(a,n-a-1,128)).astype(int))
    assert np.isfinite(w).all() and np.isfinite(s).all()
    return w,s
def aggregate(rows,keys,measures):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k]for k in keys)].append(r)
    out=[]
    for ix,v in d.items():
        out.append(dict(**dict(zip(keys,ix)),**{m:np.mean([float(r[m])for r in v]) for m in measures}))
    return out
def splits():
    _,surf,moves,grid=meta()
    for h in range(5):
        for a in range(4):
            src=grid[np.arange(5)!=h,a].reshape(-1)
            for b in range(4):
                q=grid[h,b]
                assert not set(src)&set(q)
                yield dict(surface=surf[h],source=moves[a],target=moves[b],case='same' if a==b else 'new'),src,q
def paired():
    _,surf,moves,g=meta()
    for h in range(5):
        for i,(u,v) in enumerate(itertools.combinations(range(4),2)):
            p=[u,v];o=sorted(set(range(4))-set(p))
            train=g[np.arange(5)!=h][:,p,:].transpose(0,2,1).reshape(96,2)
            test=g[h,p,:].T
            a=g[np.arange(5)!=h][:,o,:].transpose(0,2,1).reshape(96,2)
            b=g[h,o,:].T
            assert len(set(np.concatenate([r.ravel()for r in [train,test,a,b]])))==480
            yield dict(fold=6*h+i,surface=surf[h],probe0=moves[u],probe1=moves[v],option0=moves[o[0]],option1=moves[o[1]]),train,test,a,b
