"""Summaries keep the sequence as the sampling unit. Paired comparisons."""
import csv
import numpy as np
from active import ROOT,save,PRICE
from experiment import R,T,SCENES,CONFIG,CV

def read(name):
    with open(ROOT/(name+'.csv')) as f:
        return list(csv.DictReader(f))

def subset(rows,**kw):
    return [r for r in rows if all(r[k]==v for k,v in kw.items())]

def col(rs,k):
    return np.array([float(r[k]) for r in rs])

def series(rs,k='loss'):
    assert np.array_equal(col(rs,'rep'),np.arange(R))
    return col(rs,k)

def paired(a,b,rep):
    d=b-a
    low,high=np.quantile(d[rep].mean(1),[.025,.975])
    return dict(target=a.mean(),control=b.mean(),saving=d.mean(),relative=100*d.mean()/b.mean(),
                low=low,high=high,wins=int((d>0).sum()),tie=int((d==0).sum()),n=len(d))

def main():
    e=read('episodes')
    d=read('diagnosis')
    lock=read('locked')
    cal=read('calibration')
    for r in lock:
        method=r['method']
        scores=[col([x for x in cal if x['method']==method and float(x['param'])==v],'loss').mean()
            for v in CONFIG[method]]
        assert float(r['param'])==CONFIG[method][np.argmin(scores)]
        assert len(subset(cal,method=method))==CV*len(scores)
    sched=np.load(ROOT/'schedules.npy')
    assert sched.shape==(len(SCENES),2,T,R)
    rep=np.random.default_rng(111201).integers(0,R,size=(20000,R))
    summary=[]
    pairs=[]
    counts=[]
    means=['loss','regret','task','audits','slide','two_options','task_slide','free_slide','p_slide_bad','p_press_bad']
    assert len(e)==len(SCENES)*7*R
    for i,scene in enumerate(SCENES):
        group=subset(e,scene=scene)
        ctrl={}
        for method in ['value','info','passive','trust','random','same_time','periodic']:
            rs=subset(group,method=method)
            metrics={k:series(rs,k) for k in means}
            ctrl[method]=metrics['loss']
            np.testing.assert_allclose(metrics['loss'],metrics['regret']+
                PRICE*(metrics['task']+metrics['audits'])/T,rtol=0,atol=1e-12)
            if method in ['value','same_time','periodic']:
                assert np.array_equal(metrics['audits'],sched[i,int(method=='periodic')].sum(0))
            if method in ['passive','trust']:
                assert np.all(metrics['audits']==0)
            summary.append(dict(scene=scene,method=method,**{k:v.mean() for k,v in metrics.items()}))
            dd=subset(d,scene=scene,method=method)
            assert col(dd,'steps').sum()==T*R and col(dd,'paid').sum()==metrics['audits'].sum()
            for state in sorted(set(r['state'] for r in dd)):
                a=subset(dd,state=state)
                s={k:int(col(a,k).sum()) for k in ['steps','aged','correct','sensor_alarm','paid','paid_slide','two_options']}
                counts.append(dict(scene=scene,method=method,state=state,**s,
                          recall=s['correct']/s['aged'] if state!='unknown' else '',
                          alarm_rate=s['sensor_alarm']/s['aged'],audits_per_1000=s['paid']/s['steps']*1000))
        assert np.array_equal(sched[i,0].sum(0),sched[i,1].sum(0))
        for name in ['value','info','passive']:
            for control,v in ctrl.items():
                if name==control or (name!='value' and control in ['same_time','periodic']): continue
                pairs.append(dict(scene=scene,method=name,other=control,**paired(ctrl[name],v,rep)))
    save('summary.csv',summary)
    save('pairs.csv',pairs)
    save('states.csv',counts)
    print('Checked calibration, paired counts, cost decomposition, timelines and diagnosis totals.')

if __name__=='__main__':
    main()
