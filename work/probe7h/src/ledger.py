"""Rebuild central paired and quota-assignment estimates without using the policy implementation."""
from pathlib import Path
import csv,statistics,math,itertools
from collections import defaultdict
def read(file):
    with Path(file+'.csv').open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def close(a,b):
    assert abs(float(a)-float(b))<1e-10,(a,b)
def cell(table,**keys):
    return next(r for r in table if all(r[k]==v for k,v in keys.items()))
def ledger():
    test=read('results/test')
    pred=read('results/predictions')
    local=read('results/local')
    cal=read('results/calibration')
    costs=read('results/series')
    summary=read('results/summary')
    groups=['primary','shift']
    def label(c):return groups[int(c.startswith(('r60_','twice_')))]
    for r in costs:
        close(r['loss'],float(r['regret'])+.08*sum(int(r[k]) for k in ['task','review','buy','add'])/3072)
    for g in groups:
        total=defaultdict(float)
        changed=defaultdict(float)
        coverage=defaultdict(list)
        episodes=defaultdict(list)
        for row in costs:
            if label(row['case'])==g:episodes[row['policy']].append(float(row['loss']))
        for k,v in episodes.items():
            close(statistics.mean(v),cell(summary,group=g,policy=k)['loss'])
        n=0
        for a,b in zip(test,pred,strict=True):
            assert all(a[k]==b[k] for k in ['case','rep','at'])
            if label(a['case'])!=g:continue
            n+=1
            y=int(a['return64'])
            for f,k in [('p','brier'),('p_count','brier_count'),('p_constant','brier_constant')]:
                total[k]+=(float(b[f])-y)**2
            x=[float(a['skip_cost'])-float(a[t+'_cost']) for t in ['skip','now','later']]
            for method in ['count','gap','value']:
                total[method]+=x[int(b[method])]
            coverage[a['case'],b['channel']].append((float(b['p']),int(b['value']),x))
        for group,vs in coverage.items():
            plans=[v[1] for v in vs]
            ranked=sorted(vs,key=lambda v:v[0])
            slots=[1]*plans.count(1)+[2]*plans.count(2)+[0]*plans.count(0)
            for name,order in [('low_first',ranked),('high_first',ranked[::-1])]:
                total[name]+=sum(v[2][k] for v,k in zip(order,slots))
                # Expected score if every permutation of exact score ties is equally likely.
                offset=0
                for p,bunch in itertools.groupby(order,key=lambda v:v[0]):
                    items=list(bunch)
                    subset=slots[offset:offset+len(items)]
                    for v in items:
                        changed[name]+=sum(v[2][k]*subset.count(k) for k in range(3))/len(items)
                    offset+=len(items)
            total['shuffle']+=sum(sum(v[2][k] for k in plans)/len(vs) for v in vs)
        for f,z in total.items():
            if f.startswith('brier'):close(z/n,cell(cal,group=g,subset='all')[f])
            else:close(z/n,cell(local,group=g,policy=f)['gain'])
        print(g,n,'Brier and plan values match. Mean gain averaging exact ties:',{k:v/n for k,v in changed.items()})
    rows=read('diagnostics/twins')
    results=read('diagnostics/twins_paired')
    sets=defaultdict(dict)
    for r in rows:sets[int(r['rep'])][r['world']]=r
    assert len(sets)==512
    for m in sets.values():
        assert set(m)==set('PRL')
        for f in ['at','predicted_return','channel','value_plan']:assert len(set(r[f] for r in m.values()))==1
        assert m['P']['supports_recovery']==m['L']['supports_recovery']
        assert int(m['P']['at'])>=int(m['P']['onset'])+64
    for w in 'PRL':
        for key in ['early','late','both']:
            x=statistics.mean(float(d[w]['none_cost'])-float(d[w][key+'_cost']) for d in sets.values())
            close(cell(results,group='all',metric=w+'_none_minus_'+key)['mean'],x)
    print(len(sets),'paired histories, all group gains independently matched.')
if __name__=='__main__':ledger()

