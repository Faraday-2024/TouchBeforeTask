import csv,hashlib,re
from pathlib import Path
import numpy as np
from audit import read,check
files=set()
for j in ['82622','82623','82626','82627','82628','82629']:
    for h,f in re.findall(r'([0-9a-f]{64})  (results/\S+)',Path(f'logs/{j}.out').read_text('utf8')):
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,(j,f)
        files.add(f)
assert files=={f.as_posix()for f in Path('results').glob('*')if f.suffix in ['.csv','.npz']}
effects=read('results/effects.csv')
main={(r['fold'],r['method'],r['seed'],r['task']):r for r in read('results/detail.csv')if r['rule']=='trust4' and r['case']=='new'}
assert len(effects)==2160
for r in effects:
    ref=main[r['fold'],r['method'],r['seed'],r['task']]
    check(float(r['weight']),float(ref['weight']))
    if r['variant']=='orig':check(float(r['norm']),float(ref['norm']))
assert len(read('results/reload.csv'))==300
print('PASS',len(files),'remote hashes, 2160 intervention weights and 720 unaltered anchors')
for field in ['diag_blocks','linear']:
    h=read('results/'+field+'.csv')
    take=['memory','self','gate1','gate4','buy','uniform','source_prior','fresh4']if field=='diag_blocks'else ['ridge','ridge_mask','ridge_gate4','ridge_buy','ridge_uniform']
    for m in take:
        for case in ['same','new']:
            z=[r for r in h if r['method']==m and r['case']==case]
            assert len(z)==10
            print(m,case,'mean, pooled, wins, weight',round(np.mean([float(r['ratio'])for r in z]),5),
                 round(sum(float(r['mse'])for r in z)/sum(float(r['ref'])for r in z),5),
                 sum(float(r['ratio'])<1 for r in z),round(np.mean([float(r['weight'])for r in z]),5))
