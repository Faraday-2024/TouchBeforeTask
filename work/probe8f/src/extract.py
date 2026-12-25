"""Select fixed-length sensor traces without running any content from the archive."""
from pathlib import Path
import numpy as np, csv, hashlib, collections, time
from prefetch import wanted,raw
from numeric import read_numbers
def digest(x):return hashlib.sha256(x).hexdigest()
def main():
    assert not Path('data/real.npz').exists()
    rows=[];wrenches=[];suction=[];indices=[];start=time.monotonic()
    for i,r in wanted():
        f=Path('data/ranges')/f'{i:04d}.deflate'
        while not f.exists() or f.stat().st_size!=int(r['compressed']):
            if time.monotonic()-start>1150 or not Path('results/prefetch.lock').exists():raise RuntimeError(str(f))
            time.sleep(2.)
        content=raw(f,r)
        try:rec=read_numbers(content)
        except Exception:
            print('format exception',i,r['name']);raise
        surface,action,mass,velocity,acc,dyn,_=Path(r['name']).stem.split('_')
        t=rec['T'];a=rec['raw_wrench'];b=rec['suction'].ravel()
        n=len(a);cut=n//20
        ix=np.rint(np.linspace(cut,n-1-cut,128)).astype('<i4')
        assert len(np.unique(ix))==128
        w=a[ix].astype('<f8');s=b[ix].astype('<f8')
        invalid=','.join(k for k,v in rec.items()if not np.isfinite(v).all())
        primary=np.linalg.norm(a[:,:3],axis=1)
        rows.append(dict(id=len(rows),idx=i,name=r['name'],surface=surface,action=action,mass=int(mass[:-1]),speed=float(velocity[:-1]),acc=float(acc[:-1]),dyn=dyn,
           samples=n,times=len(t),reversals=int((np.diff(t)<0).sum()),ties=int((np.diff(t)==0).sum()),
           invalid=invalid,constant_w=int(np.ptp(primary)==0),constant_s=int(np.ptp(b)==0),
           flat_w128=int(np.ptp(np.linalg.norm(w[:,:3],axis=1))==0),flat_s128=int(np.ptp(s)==0),
           crc=r['crc'],sha256=digest(content),wsha=digest(w.tobytes()),ssha=digest(s.tobytes())))
        wrenches.append(w);suction.append(s);indices.append(ix)
        if len(rows)%80==0:print('read',len(rows),round(time.monotonic()-start,1),flush=True)
    print('samples',min(r['samples']for r in rows),max(r['samples']for r in rows))
    print('offset',dict(collections.Counter(r['samples']-r['times']for r in rows)))
    for name in ['invalid','constant_w','constant_s','flat_w128','flat_s128','ties','reversals']:
        print(name,sum(bool(r[name]) for r in rows))
    for name in ['sha256','wsha','ssha']:print('unique',name,len(set(r[name]for r in rows)))
    assert len(set(r['sha256']for r in rows))==len(rows)==480
    with open('data/trials.csv','x',newline='',encoding='utf8')as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
    np.savez_compressed('data/real.npz',wrench=wrenches,suction=suction,index=indices)
    for f in ['data/real.npz','data/trials.csv']:print(digest(Path(f).read_bytes()),f)
if __name__=='__main__':main()
