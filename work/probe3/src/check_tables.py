"""Offline audit. Run from project root after the result tables have been populated."""
import csv
from pathlib import Path
from itertools import product
import numpy as np

def read(name):
    with (Path('results')/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def score_binary(p,y,code):
    # Evaluate by visiting ordered pairs of the actual three regions.
    gains=[]
    for u in y.T:
        loss,random=0.,0.
        for i,j in product(range(len(u)),repeat=2):
            mass=p[i]*p[j]
            a,b=code[i],code[j]
            avg=lambda k:np.average(u[code==k],weights=p[code==k])
            va,vb=avg(a),avg(b)
            picked=u[i] if va>vb else u[j] if va<vb else (u[i]+u[j])/2
            loss+=mass*(max(u[i],u[j])-picked)
            random+=mass*abs(u[i]-u[j])/2
        gains.append(100*(1-loss/random))
    return np.mean(gains)

def threshold():
    row=next(r for r in read('threshold') if r['condition']=='two_cuts' and r['quantile']=='0.25')
    s=np.asarray([float(r['slip_mm']) for r in read('physics') if r['test']=='1'])
    n=(s<=float(row['low_mm'])).sum()
    m=(s>float(row['high_mm'])).sum()
    p=np.array([n,len(s)-n-m,m])/len(s)
    assert np.allclose(p,[.30,.45,.25])
    y=np.array([[1.,0],[0,0],[0,1]])
    maps=[np.array((0,*z)) for z in product([0,1],repeat=2)]
    gains=[score_binary(p,y,code) for code in maps]
    assert abs(max(gains)-float(row['late_bound']))<1.e-8
    assert score_binary(p,y,np.arange(3))==100.
    print('three regions',p,'four partitions',np.round(gains,5),'two bits',100)

def main():
    threshold()
    summaries=read('summary')
    def gain(f,name):
        return float(next(a['avg_gain'] for a in summaries if a['family']==f
                            and a['bits']=='4' and a['method']==name))
    diff=[gain(f,'equal')-gain(f,'friction') for f in ('independent','shared')]
    paired=[float(r['difference']) for r in read('contrasts') if r['bits']=='4']
    assert len(paired)==32 and abs(np.mean(paired)-diff[0]+diff[1])<1e-9
    print('primary interaction',np.mean(paired))
    rr=read('real_splits')
    assert len(rr)==600
    for g in read('real_summary'):
        r=[a for a in rr if (a['robot'],a['bits'])==(g['robot'],g['bits'])]
        assert len(r)==150
        assert all(float(a['oracle_gap'])>=-1.e-8 for a in r)
        assert abs(np.mean([float(a['held_early'])-float(a['held_late']) for a in r])-float(g['held_gap']))<1e-8
    scores=read('unseen_splits')
    summ=read('unseen')
    assert len(summ)==114 and len(scores)==3420
    for g in summ:
        for task in ['hold','drop']:
            r=[a for a in scores if a['task']==task and all(a[k]==g[k] for k in ('robot','mode','reg','bits','seed'))]
            assert sum(int(a['queries']) for a in r)==67500
            loss=sum(float(v['absolute'])-float(v['signed']) for v in r)
            denom=sum(float(v['absolute']) for v in r)
            assert abs(100*(1-loss/denom)-float(g[task]))<1e-8
    print('600 known-set splits and 114 unseen summaries reconciled')

if __name__=='__main__':
    main()
