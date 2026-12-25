"""Independent ledger validation without the policy modules or bootstrap implementation."""
import csv, math, statistics
from pathlib import Path
from collections import defaultdict
def rows(name):
    with Path('results',name+'.csv').open() as f:yield from csv.DictReader(f)
def close(a,b):
    assert abs(a-b)<1e-10,(a,b)
for name in ('audit','reuse'):
    keep=defaultdict(list)
    for r in rows(name):
        d={k:float(v) for k,v in r.items() if k not in ('case','policy')}
        assert int(d['time'])==d['time'] and 0<=d['time']<=1024
        alarm=d['time']<1024
        assert alarm==(d['peak']>=20)==bool(d['alarm'])
        assert (d['time']<d['cut'])==bool(d['early'])
        assert (alarm and d['time']>=d['cut'])==bool(d['detected'])
        assert d['delay']==(d['time']-d['cut']+1 if d['detected'] else 1024-d['cut'])
        close(d['fee'],.08*(1+d['extra']/1024))
        close(d['loss'],d['error']+d['fee'])
        keep[r['case'],r['policy']].append(d)
    for r in rows(name+'_summary'):
        group=r['group'];p=r['policy']
        seq=keep[group,p] if group!='mixture' else keep['swap',p]+keep['missing',p]
        assert len(seq)==int(r['n'])
        for k,v in r.items():
            if v!='' and k in seq[0]:close(statistics.fmean(x[k] for x in seq),float(v))
    print(name,'all hit dates, thresholds, totals, means and mixture verified.')
def loss(p,g):
    return statistics.fmean(r['loss'] for r in keep[g,p])
for other in ('never','floor4','each4'):
    a=loss('reuse','swap')-loss(other,'swap')
    b=loss('reuse','missing')-loss(other,'missing')
    assert a*b<0
    print('Sample mixture crossover, reuse vs',other,round(a/(a-b),6))
dyn=defaultdict(list)
for r in rows('dynamic'):
    close(.08*(1+float(r['A'])+float(r['B'])),float(r['fee']))
    close(float(r['loss']),float(r['fee'])+float(r['error']))
    dyn[r['case'],r['policy']].append(r)
for rule in ('none','onlyA'):
    for a,b in zip(dyn['same',rule],dyn['swap',rule],strict=True):
        assert a['rep']==b['rep']
        for k in ('wrong','last128','right128'):close(float(a[k]),.5)
print('All dynamic receipts and indistinguishable A-only comparisons matched.')
def exact_counts(d):
    return [sum(int(r[k]) for r in d) for k in ('alarm','early','detected')]
assert exact_counts(keep['missing','reuse'])==[254,1,253]
assert exact_counts(keep['same','reuse'])[0]==4
assert exact_counts(keep['same','selected'])[0]==256
print('Independent count check, missing 254 = 1 early + 253 later, false positives 4 and 256.')

