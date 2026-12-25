"""Verify grouping, intervention anchors, independent consistency of pair aggregates."""
from audit import *
from collections import defaultdict
def main():
    m=rows('data/trials.csv')
    h=rows('results/detail.csv')
    h2=rows('results/intervene.csv')
    key=lambda r:(r['method'],r['fold'],r['action'],r['seed'])
    a={key(r):r for r in h}
    seen=set()
    assert len(h2)==576
    for r in h2:
        j=(key(r),r['variant'])
        assert j not in seen and a[key(r)]['day']=='same'
        seen.add(j)
        assert 0<=float(r['acc'])<=1 and np.isfinite(float(r['norm']))
        if r['variant']=='original':
            for k in ['acc','norm','mae']:check(val(r,k),val(a[key(r)],k))
    h3=rows('results/reload.csv')
    assert len(h3)==72 and max(float(r['relative'])for r in h3)<.0005
    for met in ['future','shuffle','recon','delta','delta_shuffle','random']:
        for variant in ['original','permute','mean','baseline']:
            rr=[r for r in h2 if r['method']==met and r['variant']==variant]
            assert len(rr)==24
            print(met,variant,*(round(np.mean([float(r[k])for r in rr]),6) for k in ['acc','norm']))
    pairs=rows('results/pairs.csv');summary=rows('results/local.csv')
    assert len(pairs)==2400 and len(summary)==32
    for r in summary:
        h=[x for x in pairs if x['method']==r['method'] and x['action']==r['action']]
        assert len(h)==75
        check(np.mean([val(x,'score')for x in h]),val(r,'mean'))
        for c in set(x['content']for x in m):
            zz=[x for x in h if x['content']==c]
            assert len(zz)==15
            check(np.mean([val(x,'score')for x in zz]),val(r,c))
            time=sorted([row for row in m if row['content']==c and row['action']==['vertical','rotation'][int(r['action'])]],key=lambda y:float(y['start']))
            assert {(x['first'],x['second'])for x in zz}=={(x['id'],y['id']) for x,y in zip(time[::2],time[1::2])}
    print('PASS: intervention anchors, grouping of 150 distinct adjacent comparisons and 32 aggregate rows')
if __name__=='__main__':main()
