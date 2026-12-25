"""Reconcile out-of-sample policies and conditional assignment effects using only the CSV records."""
import math,csv,statistics,itertools
from collections import defaultdict
from pathlib import Path
def read(file):
    with Path('results',file+'.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def find(rows,**kw):return next(r for r in rows if all(r[k]==v for k,v in kw.items()))
def check(x,y):assert abs(float(x)-float(y))<1e-10,(x,y)
def scalar(row,policy,term):
    score=0.
    for c in model[policy]:
        feat=c['feature']
        score+=float(c[term])*(1. if feat=='intercept' else float(row[feat]))
    return score
def flag(c):
    return 'shift' if c.startswith(('twice','r60')) else 'primary'
def run():
    series=read('series')
    summary=read('summary')
    local=read('local')
    tests=read('test')
    forecasts=read('predictions')
    for a in series:
        f=sum(int(a[k]) for k in ['review','buy','task','add'])*.08/3072
        check(a['loss'],float(a['regret'])+f)
    print('All',len(series),'full run charges reconciled.')
    for g in ['primary','shift']:
        policies=defaultdict(list)
        for r in series:
            if flag(r['case'])==g:policies[r['policy']].append(float(r['loss']))
        for p,x in policies.items():
            check(statistics.mean(x),find(summary,group=g,policy=p)['loss'])
        strata=defaultdict(list)
        scores=[]
        actual=[]
        interactions=[]
        for r,p in zip(tests,forecasts,strict=True):
            if flag(r['case'])!=g:continue
            assert all(r[k]==p[k] for k in ['case','rep','at'])
            check(p['gain_est'],scalar(r,'learn','gain'))
            check(p['pred'],max(0,min(1,scalar(r,'learn','change'))))
            use=scalar(r,'learn','gain')>0
            assert use==bool(int(float(p['learn_on'])))
            first=int(float(r['first_positive']))
            for rule in ['wait','offer']:
                old=float(r[rule+'_keep'])
                new=float(r[rule+'_erase'])
                received=int(r[rule+'_at'])>=33
                if not received:check(old,new)
                check(r[rule+'_discord'],new if received and not first and int(r[rule+'_pos']) else old)
                check(r[rule+'_first'],new if received and not first else old)
            benefit=float(r['wait_discord'])-float(r['offer_discord'])
            effect=float(r['offer_keep'])-float(r['offer_discord'])-float(r['wait_keep'])+float(r['wait_discord'])
            check(r['interaction'],effect)
            interactions.append(effect)
            strata[r['case'],r['channel'],r['offer_paid']].append((use,benefit))
            actual.append(float(r['offer_discord'] if use else r['wait_discord']))
            scores.append(float(r['wait_discord']))
        for q in strata.values():
            # Exact expectation from all circular shifts of the selected labels.
            shifts=sum(sum(s*entry[1] for entry,s in zip(q,(q[(i+l)%len(q)][0] for i in range(len(q))))) for l in range(len(q)))
            scores.append(-shifts/len(q))
        s=find(local,group=g)
        check(s['shuffle'],math.fsum(scores)/len(actual))
        check(s['interaction'],statistics.mean(interactions))
        check(s['learn'],statistics.mean(actual))
        print(g,len(actual),'windows. Scalar choices, gain interactions, and quota permutations independently match.')
    worlds=read('paired_worlds')
    d=defaultdict(dict)
    for r in worlds:d[r['rep']][r['case']]=r
    for v in d.values():
        assert len(v)==4
        assert all(len({r[f] for r in v.values()})==1 for f in ['at','channel','assigned'])
        assert all(v['stay'][f]==v['jitter'][f]==v['relapse'][f] for f in ['first_positive','first_impact','log_ratio'])
        if int(v['jitter']['restore'])>=33:
            for f in ['normal','independent','age','review','ordinary','shadow_shift']:
                assert v['stay'][f]==v['jitter'][f]==v['relapse'][f]
    print(len(d),'prefixes. Same initial observation and pre-restoration states as applicable.')
if __name__=='__main__':
    model=defaultdict(list)
    for r in read('models'):model[r['model']].append(r)
    run()

