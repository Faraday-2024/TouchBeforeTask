"""Recheck downloaded batch outputs and derived statistics."""
from pathlib import Path
import re,hashlib
from audit import rows as read,check
import numpy as np
def main():
    h={}
    for log in Path('logs').glob('*.out'):
        for sha,filename in re.findall(r'([0-9a-f]{64})  (results/\S+)',log.read_text(encoding='utf8')):
            assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==sha,filename
            h[filename]=sha
    expected={str(f.as_posix())for f in Path('results').glob('*')if f.suffix in ['.csv','.npz'] and f.stem not in ['strata','rates']}
    print('remote files matched',len(h),'remaining',sorted(expected-set(h)))
    assert not expected-set(h)
    details=read('results/choices.csv')
    for file,group in [('choice_summary',['method','task','price']),('choice_seeds',['method','task','seed']),('choice_surfaces',['surface','method','task','price'])]:
        fields=['cost','rate','stop','always','uniform','mismatch','oracle','regret','base_gap']
        by={}
        for r in details:
            if file=='choice_seeds' and float(r['price'])!=.05:continue
            by.setdefault(tuple(r[k]for k in group),[]).append([float(r[k])for k in fields])
        for r in read('results/'+file+'.csv'):
            check([float(r[k])for k in fields],np.mean(by.pop(tuple(r[k]for k in group)),axis=0),file)
        assert not by
    print('PASS three summaries')
if __name__=='__main__':main()
