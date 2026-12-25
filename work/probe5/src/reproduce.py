"""Recompute in a new folder without overwriting source results. Python 3.10+, NumPy only."""
from pathlib import Path
import os
import sys
import shutil
import subprocess
import hashlib
import csv
import datetime
import numpy as np

base=Path(__file__).resolve().parent.parent
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k]='1'
tag=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
root=base/'runs'/tag
root.mkdir(parents=True,exist_ok=False)
(root/'src').mkdir()
for name in ['controller','experiment','active','belief','audit','extra','timing','mechanism','example','check']:
    shutil.copyfile(base/'src'/(name+'.py'),root/'src'/(name+'.py'))
(root/'results').mkdir()
shutil.copyfile(base/'results/bank.csv',root/'results/bank.csv')
print('Reproduction directory',root,flush=True)
for stage in ['experiment','audit','extra','timing','mechanism','check']:
    print('Running',stage,flush=True)
    subprocess.run([sys.executable,'-B','-u','src/'+stage+'.py'],cwd=root,check=True)
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

rows=[]
for p in sorted((base/'results').iterdir()):
    if p.name=='bank.csv' or p.suffix not in ('.npz','.npy','.csv'):
        continue
    q=root/'results'/p.name
    if not q.exists():
        raise RuntimeError(p.name+' missing from reproduction')
    same=digest(p)==digest(q)
    delta=0.
    if not same:
        if p.suffix=='.npz':
            with np.load(p) as x,np.load(q) as y:
                assert set(x.files)==set(y.files)
                delta=max(float(np.max(abs(x[k]-y[k]))) for k in x.files)
        elif p.suffix=='.npy':
            delta=np.max(abs(np.load(p)-np.load(q)))
        else:
            with p.open(encoding='utf-8') as f,q.open(encoding='utf-8') as g:
                for row,new in zip(csv.reader(f),csv.reader(g),strict=True):
                    for a,b in zip(row,new,strict=True):
                        if a!=b:
                            delta=max(delta,abs(float(a)-float(b)))
    rows.append((p.name,int(same),delta))
with (root/'verification.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['table','byte_identical','max_abs_difference'])
    w.writerows(rows)
print('Recomputed',len(rows),'outputs. Byte-identical:',sum(z[1] for z in rows),
      'max absolute difference:',max(z[2] for z in rows),flush=True)
if any(not np.isfinite(z[2]) or z[2]>1.e-8 for z in rows):
    raise RuntimeError('Results differ. Inspect verification.csv for the first divergence.')
