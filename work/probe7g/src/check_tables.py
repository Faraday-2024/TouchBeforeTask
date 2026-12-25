"""Second accounting and diagnostic checks from the per-sequence rows only. Standard library."""
import csv,statistics,random,math
from pathlib import Path
def read(file):
    with Path('results',file+'.csv').open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def get(rows,**kw):
    return [r for r in rows if all(r[k]==v for k,v in kw.items())]
def one(rows,**kw):
    values=get(rows,**kw)
    assert len(values)==1
    return values[0]
def close(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-12,rel_tol=0),(a,b)
def closed():
    for prefix in ['','stress_']:
        records=read(prefix+'series')
        ss=read(prefix+'summary')
        for r in records:
            cost=sum(int(r[k]) for k in ['task','review','buy','add'])*.08/3072+float(r['regret'])
            close(cost,r['loss'])
            if prefix:
                for price,name in [(.08,'plus08'),(.4,'plus40')]:
                    close(cost+price*int(r['restart'])/3072,r[name])
        print(prefix or 'main',len(records),'ledgers checked')
    d=read('series')
    pp=read('paired')
    weights=dict(stable=2,temp_s=1,temp_p=1,twice_s=1,twice_p=1,perm_s=1,perm_p=1)
    scores={}
    for r in d:
        if r['case'] in weights:
            key=r['policy']
            row=scores.setdefault(key,[0.]*64)
            row[int(r['rep'])]+=weights[r['case']]*float(r['loss'])/8
    for ref in ['backoff','fixed32','map','grid','dispute','clock','joint','once']:
        diff=[x-y for x,y in zip(scores[ref],scores['adapt'])]
        close(statistics.mean(diff),one(pp,group='primary',metric='loss',ref=ref)['mean'])
        if ref in ['fixed32','backoff']:
            rng=random.Random(838071)
            means=sorted(sum(rng.choices(diff,k=64))/64 for _ in range(20000))
            print('Reference minus adapt, another bootstrap',ref,statistics.mean(diff),means[499],means[19500])
def timing():
    allrows=read('fork_series')
    pp=read('fork_paired')
    eligible=[r for r in allrows if r['eligible']=='1']
    assert len(eligible)==int(one(pp,group='all',contrast='shuffle_minus_based')['n'])
    contrasts=[]
    # Average all cyclic shifts of the response labels. Each label visits every position once.
    for case in sorted(set(r['case'] for r in allrows)):
        sample=get(eligible,case=case)
        n=len(sample)
        if not n:continue
        big=[int(r['big']) for r in sample]
        costs=[]
        for k in range(n):
            total=sum(float(r['early4_cost' if big[(j+k)%n] else 'late64_cost']) for j,r in enumerate(sample))
            costs.append(total)
        delta=statistics.mean(costs)-costs[0]
        close(delta/n,one(pp,group=case,contrast='shuffle_minus_based')['mean'])
        contrasts.append(delta)
        print(case,n,'complete,',sum(big),'large changes, shift contrast',round(delta/n,8))
    close(sum(contrasts)/len(eligible),one(pp,group='all',contrast='shuffle_minus_based')['mean'])
    print('Exact conditional expectation of permutation independently matched.')
    for arm,wait in [('early4',4),('late64',64),('none',None)]:
        paid=0
        for r in eligible:
            delay=int(r[arm+'_wait'])
            paid+=float(r[arm+'_paid'])
            assert delay<0 or (wait is not None and delay>wait)
            close(r[arm+'_paid'],int(0<delay<=384))
            close(r[arm+'_cost'],float(r[arm+'_raw'])+float(r[arm+'_fee']))
        print(arm,int(paid),'additional checks in',len(eligible),'windows')
if __name__=='__main__':
    closed()
    timing()

