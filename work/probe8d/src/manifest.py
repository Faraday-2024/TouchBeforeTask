from pathlib import Path
import hashlib,csv,os
m=list(csv.DictReader(open('data/trials.csv')))
assert len(m)==len(set(r['touch_sha']for r in m))==len(set(r['start']for r in m))==300
assert len(set(r['content']for r in m))==5
for k in ['vertical','rotation']:
    a=[r for r in m if r['action']==k]
    assert len(a)==150
    for c in sorted(set(r['content']for r in a)):
        t=[r for r in a if r['content']==c]
        assert len(t)==len(set(r['trial']for r in t))==30
        print(k,c,set(r['date'] for r in t),min(float(r['start'])for r in t),max(float(r['start'])for r in t))
    for key in ['seconds','touch_unique','touch_ms','joint_ms','active','lo','hi']:
        u=[float(r[key])for r in a]
        print(k,key,min(u),max(u))
    assert max(float(r['touch_ms'])for r in a)<40
    assert max(float(r['joint_ms'])for r in a)<20
    assert min(int(r['touch_unique'])for r in a)>=135
with open('docs/checks.sha256','x',encoding='ascii',newline='\n')as f:
    for p in ['data/real.npz','data/trials.csv','docs/protocol.md','docs/interventions.md','src/common.py','src/train.py','src/score.py','src/intervene.py','src/audit.py','src/extract.py','src/download.py','src/raw.py','train.sbatch','intervene.sbatch']:
        print(hashlib.sha256(Path(p).read_bytes()).hexdigest(),p,sep='  ',file=f)
print('manifest complete')
