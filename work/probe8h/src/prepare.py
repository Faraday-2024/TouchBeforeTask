"""Explicit QC amendment. Populate both the original strict and the inclusive fixed-threshold index."""
from pathlib import Path
import numpy as np,json,csv,hashlib,fastparquet,sys
def digest(x):return hashlib.sha256(x).hexdigest()
def extract(i,k,direction,repeat):
    name=f'sensor_data/{k}/{i}/{i}_{direction}_40_500_{repeat}.parquet'
    rows=json.loads(Path(f'data/index/{k}_{i}.json').read_bytes())
    ref=next(r for r in rows if r['path']==name)
    file=Path('data')/name
    sha=digest(file.read_bytes());assert sha==ref['lfs']['oid']
    cols=['X','Y','Z']if k=='accel'else['force']
    obj=fastparquet.ParquetFile(file)
    assert obj.columns==['time_ns']+cols
    frame=obj.to_pandas()
    t=frame.time_ns.to_numpy();a=np.ascontiguousarray(frame[cols].to_numpy(),dtype='<f4')
    assert t.dtype==np.dtype('int64')
    bad=[]
    if len(a)<12288:bad.append('short')
    if not np.isfinite(a).all():bad.append('nonfinite')
    if len(a)and not np.ptp(a,axis=0).any():bad.append('constant')
    early=a[3072:7168];later=a[8192:12288]
    flat_first=bool(len(early)>0 and not np.ptp(early,axis=0).any())
    flat_later=bool(len(later)>0 and not np.ptp(later,axis=0).any())
    if k=='accel' and not bad:
        if flat_first:bad.append('flat_first')
        if flat_later:bad.append('flat_later')
    def span(l,r):return int(t[r-1]-t[l])if len(t)>=r else -1
    row=dict(texture=i,sensor=k,angle=direction,repeat=repeat,path=name,sha256=sha,rows=len(t),
      t0=int(t[0])if len(t)else -1,t1=int(t[-1])if len(t)else -1,ties=int(sum(np.diff(t)==0)),
      reversals=int(sum(np.diff(t)<0)),early_ns=span(3072,7168),later_ns=span(8192,12288),
      raw_sha=digest(a.tobytes()),early_sha=digest(early.tobytes()),later_sha=digest(later.tobytes()),flat_first=int(flat_first),flat_later=int(flat_later),invalid=','.join(bad))
    return row,early,later
def group(i):
    p=np.empty((2,2,2,4096,3),dtype='<f4')
    a=np.empty((2,2,4096,3),dtype='<f4')
    f=np.empty((2,2,4096),dtype='<f4')
    info=[]
    for j,d in enumerate([0,90,45,135]):
        for r in (0,1):
            rec,early,late=extract(i,'accel',d,r);info.append(rec)
            if j<2:
                if not rec['invalid']:p[j,r]=np.stack([early,late])
            else:
                if not rec['invalid']:a[j-2,r]=late
                meta,_,force=extract(i,'force',d,r);info.append(meta)
                if not meta['invalid']:f[j-2,r]=force[:,0]
    return info,(p,a,f)
def main():
    if '--schema' in sys.argv:
        # No means, labels, signal plots or evaluations. Shapes only.
        rows,ar=group(0)
        print('schema',len(rows),[v.shape for v in ar],'invalid',sum(bool(r['invalid'])for r in rows))
        return
    lines=Path('docs/files.sha256').read_text().splitlines()
    assert len(lines)==1416 and all(digest(Path(f).read_bytes())==s for s,f in (l.split('  ') for l in lines))
    for p in ('data/probes.npz','data/targets.npz','data/records.csv','data/folds.csv'):assert not Path(p).exists()
    cols=[];samples={};bad=set();flatforce=set()
    for i in range(118):
        records,signals=group(i)
        if any(r['invalid']for r in records):bad.add(i)
        if any(r['sensor']=='force'and (r['flat_first']or r['flat_later'])for r in records):flatforce.add(i)
        cols.extend(records);samples[i]=signals
        if i%10==9:print('processed',i+1,flush=True)
    for k in ['accel','force']:
        for h in ['raw_sha','early_sha','later_sha']:
            dup={}
            for r in cols:
                if r['sensor']==k:dup.setdefault(r[h],[]).append(r['texture'])
            print(k,h,'collisions',sum(len(v)>1 for v in dup.values()),'across textures',sum(len(set(v))>1 for v in dup.values()))
            if k=='accel' and h in ('raw_sha','early_sha'):
                for v in dup.values():
                    if len(set(v))>1:bad.update(v)
    fold={int(i):k for k,v in enumerate(np.array_split(np.random.default_rng(8041).permutation(118),5))for i in v}
    with open('data/records.csv','x',newline='',encoding='utf8')as f:
        writer=csv.DictWriter(f,fieldnames=list(cols[0]));writer.writeheader();writer.writerows(cols)
    with open('data/folds.csv','x',newline='',encoding='utf8')as f:
        writer=csv.writer(f);writer.writerow(['texture','fold','exclude','strict_exclude'])
        writer.writerows((i,fold[i],int(i in bad),int(i in bad|flatforce))for i in range(118))
    valid=sorted(set(range(118))-bad)
    print('flat force windows',len(flatforce),'strict available',len(set(valid)-flatforce))
    for k in ('force','accel'):
        for j in ('early_ns','later_ns'):
            print(k,j,np.percentile([r[j]for r in cols if r['sensor']==k],[0,25,50,75,100]))
    print('excluded',sorted(bad),'valid',len(valid),'ties',sum(r['ties'] for r in cols),'reversals',sum(r['reversals'] for r in cols))
    assert len(valid)>0
    datasets=[np.stack([samples[i][k]for i in valid])for k in range(3)]
    for name,fields in [('probes',dict(x=datasets[0],fold=np.array([fold[i]for i in valid]),strict=np.array([i not in flatforce for i in valid]))),('targets',dict(accel=datasets[1],force=datasets[2]))]:
        path=Path('data')/(name+'.npz')
        with path.open('xb')as f:np.savez_compressed(f,**fields)
        print(path,path.stat().st_size,digest(path.read_bytes()))
if __name__=='__main__':main()
