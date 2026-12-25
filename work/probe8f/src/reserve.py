"""Unseen surfaces for the separate post-design replication. Pure archive retrieval and time selection."""
from pathlib import Path
from prefetch import get,raw
from numeric import read_numbers
import collections,hashlib,numpy as np,csv,concurrent.futures
from shared import save,read
def members():
    rows=read('docs/fera_index.csv')
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):
        s,a,m,v,acc,d,_=Path(r['name']).stem.split('_')
        if s in ['grit-120','grit-320','sinusoidal-xy-union']:groups[s,m,d].append((i,r))
    selected=sorted(t for h in groups.values()if len(h)==4 for t in h)
    assert len(selected)==112 and len({i for i,r in selected}&{int(q['idx'])for q in read('data/trials.csv')})==0
    return selected
def main():
    assert not Path('data/hold.npz').exists()
    tab=members()
    print('held',len(tab),sum(int(r['compressed'])for i,r in tab),flush=True)
    with concurrent.futures.ThreadPoolExecutor(2)as ex:
        for i in range(0,len(tab),8):
            stats=collections.Counter(ex.map(get,tab[i:i+8]))
            print(i+8,dict(stats),flush=True)
            assert not stats['fail']
    meta=[];data=[];inds=[]
    for ix,r in tab:
        b=raw(Path('data/ranges')/f'{ix:04d}.deflate',r)
        v=read_numbers(b)
        a=v['raw_wrench'];n=len(a)
        assert all(np.isfinite(z).all()for z in v.values()) and np.ptp(a)>0
        idx=np.rint(np.linspace(n//20,n-1-n//20,128)).astype('<i4')
        assert len(set(idx))==128
        h=a[idx].astype('<f8')
        s,act,m,v,acc,d,_=Path(r['name']).stem.split('_')
        meta.append(dict(id=len(data),idx=ix,surface=s,action=act,mass=int(m[:-1]),dyn=d,samples=n,sha256=hashlib.sha256(b).hexdigest(),wsha=hashlib.sha256(h.tobytes()).hexdigest()))
        data.append(h);inds.append(idx)
    assert len({r['sha256']for r in meta+read('data/trials.csv')})==592
    assert len({r['wsha']for r in meta+read('data/trials.csv')})==592
    save('data/hold.csv',meta)
    np.savez_compressed('data/hold.npz',wrench=data,index=inds)
    print('verified holdout',len(data),hashlib.sha256(Path('data/hold.npz').read_bytes()).hexdigest())
if __name__=='__main__':main()
