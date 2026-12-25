"""Independent CSV audit of common-grace-period histories and outcome heterogeneity."""
from pathlib import Path
import csv, math, io, sys, statistics
def read(k):
    with Path('diagnostics',k+'.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def check(a,b):assert abs(float(a)-float(b))<1e-10,(a,b)
def positive(a):return a>1e-10
def diff(row):
    return float(row['wait_discord'])-float(row['offer_discord'])
def mean(x):return statistics.mean(x)
def audit():
    rows=read('duration')
    lookup={(int(v['rep']),int(v['length'])):v for v in rows}
    assert len(lookup)==len(rows)
    ids=sorted(set(k[0] for k in lookup))
    assert ids==list(range(512))
    for i in ids:
        first=lookup[i,8]
        for d in [8,24,48,95]:
            r=lookup[i,d]
            check(diff(r),r['gain'])
            check(float(r['wait_keep'])-float(r['offer_keep']),r['gain_keep'])
            check(diff(r),float(r['front'])+float(r['tail']))
            check(diff(r)+.08*int(r['offer_paid']),r['equal_fee'])
            check(float(r['front']),float(r['wait_prefix_cost'])-float(r['offer_prefix_cost']))
            assert bool(int(r['early_paid']))==(int(r['offer_source'])==3 and 33<=int(r['offer_at'])<=40)
            for k in ['front','channel','wait_prefix_cost','offer_prefix_cost','early_paid','first_positive','age','log_ratio','normal','shadow_shift']:
                check(r[k],first[k])
            if int(first['early_paid']):
                for k in ['offer_at','offer_source','offer_pos','offer_paid','offer_discard']:
                    check(r[k],first[k])
    groups={'all':ids,'paid_by_40':[i for i in ids if int(lookup[i,8]['early_paid'])]}
    for c,tag in enumerate(['slide','press']):
        groups[tag]=[i for i in groups['paid_by_40'] if float(lookup[i,8]['channel'])==c]
    for v in read('duration_summary'):
        d=int(v['length'])
        members=groups[v['group']]
        assert len(members)==int(v['n'])
        for name in ['gain','gain_keep','front','tail','equal_fee']:
            check(v[name],mean(float(lookup[i,d][name]) for i in members))
    report=[]
    for tag,ix in groups.items():
        a=[diff(lookup[i,8]) for i in ix]
        b=[diff(lookup[i,95]) for i in ix]
        delta=[u-v for u,v in zip(b,a)]
        m=sum(positive(-u) and positive(v) for u,v in zip(a,b))
        n=sum(positive(u) and positive(-v) for u,v in zip(a,b))
        for key,effects in [('8',a),('95',b),('95-8',delta)]:
            loo=[mean(v for i,v in zip(ix,effects) if i//128!=k) for k in range(4)]
            p=sum(positive(x) for x in effects)
            q=sum(positive(-x) for x in effects)
            report.append(dict(group=tag,length=key,N=len(ix),mean=mean(effects),median=statistics.median(effects),
                pos=p,neg=q,tie=len(ix)-p-q,short_loss_long_win=m,short_win_long_loss=n,
                omit_batch_min=min(loo),omit_batch_max=max(loo)))
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=report[0].keys())
    w.writeheader()
    w.writerows(report)
    path=Path('diagnostics/spread.csv')
    b=buf.getvalue().encode('utf8')
    if '--verify' in sys.argv:assert b==path.read_bytes()
    else:
        with path.open('xb') as f:f.write(b)
    print(len(rows),'rows and group means independently audited. Wrote or verified',len(report),'rows.')
if __name__=='__main__':audit()
