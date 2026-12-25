"""Test summary and paired comparisons for the online experiment."""
from contexts import *
import csv

def read(name):
    with open('results/'+name+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
def column(rows,k):
    return np.array([float(r[k]) for r in rows])
def paired(x,y,boot):
    d=x.astype(float)-y.astype(float)
    lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
    return dict(delta=d.mean(),lo=lo,hi=hi,wins=int((d>0).sum()),losses=int((d<0).sum()))
def calibration():
    z=read('calibration')
    assert len(z)==96*len(NULL)*len(ALL)*2
    for row in read('thresholds'):
        c=[r for r in z if all(row[k]==r[k] for k in ['method','policy'])]
        assert max(np.quantile([float(r['peak']) for r in c if r['case']==g],.95,method='higher') for g in NULL)==float(row['own'])
    print('Checked each detector cutoff on the independent validation split.')
def main():
    calibration()
    boot=np.random.default_rng(753941).integers(0,128,(20000,128))
    out=[];pairs=[];quantity=[]
    for case in CASES:
        data=read('score_'+case)
        costs=read('fees_'+case)
        assert len(data)==128*len(ALL)*4
        assert len(costs)==128*len(ALL)
        for policy in ALL:
            fee=[v for v in costs if v['policy']==policy]
            cols={k:column(fee,k) for k in fee[0] if k not in ['case','policy']}
            e=cols['extra']
            assert np.array_equal(cols['rep'],np.arange(128))
            np.testing.assert_allclose(cols['loss'],cols['regret']+PRICE*(cols['basefee']+e)/T,atol=1e-14,rtol=0)
            if policy=='base':assert e.sum()==0
            else:
                assert cols['expired'].sum()==0
                if policy=='first':reference=cols
                for key in ['blocks','extra','free','slide','regret','loss']:
                    np.testing.assert_array_equal(cols[key],reference[key])
            f=cols['focus_count'].sum()
            denom=e.sum()
            ratio=lambda k:cols[k].sum()/denom if denom>0 else ''
            quantity.append(dict(case=case,policy=policy,extra=e.mean(),total_loss=cols['loss'].mean(),
                extra_loss=PRICE*e.mean()/T,free=cols['free'].mean(),expired=cols['expired'].sum(),
                mean_wait=ratio('delay'),mean_position=ratio('slot'),train_value=ratio('v'),
                focus=f/128,focus_value=cols['focus_v'].sum()/f if f else '',
                **{'m'+str(j):cols['m'+str(j)].sum()/f if f else '' for j in range(4)}))
        for method in METHODS:
            for rule in ['own','common']:
                outcome={}
                for policy in ALL:
                    g=[r for r in data if (r['policy'],r['method'],r['threshold'])==(policy,method,rule)]
                    assert np.array_equal(column(g,'rep'),np.arange(128))
                    a=column(g,'first')
                    start=column(g,'t0')
                    hit=(a>=start)&(a<start+384)&(start>=0)
                    correct=hit&(column(g,'target')==column(g,'guess'))
                    for k,flag in [('hit',hit),('early',a<start),('correct',correct),('alarm',a<T)]:
                        assert np.array_equal(column(g,k),flag)
                    delays=(a-start+1)[correct]
                    out.append(dict(case=case,method=method,rule=rule,policy=policy,n=len(a),
                        alarm=int((a<T).sum()),early=int((a<start).sum()),hit=int(hit.sum()),
                        located=int(correct.sum()),median_if_located=np.median(delays) if len(delays) else '',
                        capped_delay=np.where(correct,a-start+1,385).mean() if case.startswith(('half','rev')) else '',
                        excessive=int(case in NULL and np.mean(a<T)>.10)))
                    outcome[policy]=correct
                if case.startswith(('half','rev')):
                    for other in ALL:
                        if other!='value':
                            pairs.append(dict(case=case,method=method,rule=rule,other=other,**paired(outcome['value'],outcome[other],boot)))
    save('summary',out);save('paired',pairs);save('exposure',quantity)
    print('Passed rep, event, cost and per-stream per-channel count checks. No expired blocks.')

if __name__=='__main__':main()
