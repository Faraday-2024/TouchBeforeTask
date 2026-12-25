"""Independent aggregation checks for the matched pair prefix and joint rate experiments."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import csv
def rows(name):
    with Path('diagnostics',name+'.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def get(data,**kw):return next(r for r in data if all(r[k]==v for k,v in kw.items()))
def check(x,y,t=1.e-9):assert abs(float(x)-float(y))<t,(x,y)
def mark(p):return .5 if abs(p-.5)<=1.e-10 else float(p>.5)
def diagnostic():
    rows0=rows('prefix')
    table=rows('prefix_summary')
    by=defaultdict(list)
    trajectories=defaultdict(list)
    for r in rows0:
        by[r['lead'],r['policy']].append(r)
        trajectories[r['policy'],r['rep'],r['initial']].append(r)
        for key in ['context','trust']:
            a=float(r[key+'_same']);b=float(r[key+'_swap'])
            check((mark(1-a)+mark(b))/2,r[key+'_accuracy'])
            check((a*a+(1-b)**2)/2,r[key+'_brier'])
            if float(r['identical']):check(a,b)
        check(sum(float(r[k]) for k in ['task','first','second','cheap','identical']),1)
        check(1-float(r['identical'])/2,r['upper'])
    assert len(trajectories)==1280 and len(by)==20
    for d in trajectories.values():
        assert [r['lead'] for r in d]==['32','128','512','end']
        assert len({r['cut'] for r in d})==1
        for k in ['upper','model_bound','reviews','fee','contacts']:
            assert [float(r[k]) for r in d]==sorted(float(r[k]) for r in d)
    for (lead,policy),v in by.items():
        assert len(v)==256
        row=get(table,group=lead,policy=policy)
        for k in ['upper','identical','model_bound','context_accuracy','trust_accuracy','context_brier','first','second']:
            check(row[k],mean(float(r[k]) for r in v))
    print('Prefix: 5120 matched records. Identity, first difference, monotonicity, and all 20 summary groups checked.')
def movement():
    d=rows('motion')
    assert len(d)==4032
    for r in d:
        check(r['fee'],.08*(int(r['task'])+int(r['review']))/3072.)
        check(r['loss'],float(r['fee'])+float(r['regret']))
    forecasts=rows('access')
    assert len(forecasts)==1152
    for r in forecasts:
        switch=int(r['case'] in ['fs','sf'])
        v=float(r['p_change'])
        check(r['accuracy'],mark(v if switch else 1.-v))
        check(r['brier'],(v-switch)**2)
    pairs=rows('joint_paired')
    count=0
    for r in pairs:
        if r['group']!='main':continue
        data=d if r['study']=='motion' else forecasts
        def average(a):
            included=[float(z[r['metric']]) for z in data if z['policy']==a and z['case'] in ['ff','fs','sf','ss']]
            assert len(included)==384
            return mean(included)
        val=average(r['ref'])-average(r['policy'])
        check(r['diff'],-val if r['metric'] in ['accuracy','right'] else val)
        count+=1
    print('Joint transfer: 4032 ledgers, 1152 observer records and',count,'main contrasts reconciled.')
if __name__=='__main__':
    diagnostic()
    movement()
