"""Isolate timing, test grid resolution and costs, and quantify paired variation."""
from experiment import *
from active import ROOT
from belief import DISC
import csv

def read(name):
    with open(ROOT/(name+'.csv')) as f:
        return list(csv.DictReader(f))

def differences():
    data=read('scores')
    out=[]
    rng=np.random.default_rng(99001)
    for scene in SCENES:
        z=[a for a in data if a['scene']==scene]
        by={k:sorted([r for r in z if r['method']==k],key=lambda r:int(r['rep'])) for k in set(r['method'] for r in z)}
        values={k:np.array([float(r['total']) for r in rows]) for k,rows in by.items()}
        for name in sorted(values):
            d=values[name]-values['adaptive']
            boot=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)
            if name.startswith('equal_'):
                assert [r['audit_count'] for r in by[name]]==[r['audit_count'] for r in by['adaptive']]
            out.append(dict(scene=scene,comparator=name,reduction=d.mean(),percent=100*d.mean()/values[name].mean(),
                            low=np.quantile(boot,.025),high=np.quantile(boot,.975),wins=(d>1e-12).sum()))
    save('differences.csv',out)

def simple(model,d,scene,spec):
    # Firmware-like alternatives. Same inputs, side policy, fees and evidence.
    x,z=observation(d,scene)
    r=x.shape[1]
    n=len(spec)*r
    ix=np.tile(np.arange(r),len(spec))
    b=np.full(n,.99)
    age=np.zeros(n,int)
    lo,hi,wait=np.repeat(np.array([s[1:] for s in spec]),r,axis=0).T
    paid=np.zeros(n)
    losses=np.zeros(n)
    for t in range(T):
        a,read,side,free,c=action(model,b,x[t,ix,:,0],lambda a:np.where(a==0,0,x[t,ix,(a-1)//2,1+(a-1)%2]))
        audit=(~free)&(b>=lo)&(b<=hi)&(age>=wait)
        seen=free|audit
        val=np.where(free,read,-1)
        pick=np.where(audit)[0]
        val[pick]=x[t,ix[pick],side[pick],1]
        b=feedback(model,b,c,val,z[t,ix,side],seen,H0)
        age=np.where(seen,0,age+1)
        paid+=audit
        losses+=d['y'][t,ix,side]-d['y'][t].min(1)[ix]+PRICE*(a!=0)+PRICE*audit
    return [dict(scene=scene,method=spec[j//r][0],rep=j%r,total=losses[j]/T,audits=paid[j]) for j in range(n)]

def audit():
    differences()
    tr,va,te,scale=bank()
    m=Learner(tr,scale)
    f=generate(va,scale,m,reps=32,seed=58631)
    specs=[('age'+str(a),0.,1.,a) for a in [12,24,48,96,192,384]]
    specs+=[('band'+str(a)+'_'+str(b),a,b,0) for a in [.05,.15,.25,.35] for b in [.45,.60,.75,.9]]
    cal=simple(m,f,'recover',specs)
    save('simple_tune.csv',agg(cal))
    chosen=[]
    for prefix in ['age','band']:
        k=min([z for z in agg(cal) if z['method'].startswith(prefix)],key=lambda z:z['total'])
        chosen.append(next(a for a in specs if a[0]==k['method']))
    print('chosen',chosen)
    d=generate(te,scale,m,reps=64,seed=59501)
    nb=m.kernels(H0)
    net=m.solve(kernels=nb)
    competitors=[]
    for scene in SCENES:
        competitors+=simple(m,d,scene,chosen)
        out,_=run(m,d,scene,[('adaptive','adaptive',0.),('none','none',0.),('period02','regular',.02)],net)
        competitors+=[dict(scene=scene,method=z['method'],rep=z['rep'],total=z['total'],audits=z['audit_count']) for z in out]
    save('simple.csv',competitors)
    save('simple_summary.csv',agg(competitors))
    series=[]
    for label,model,h,fee,discount in [('base',m,H0,PRICE,DISC),('slow',m,1/3072,PRICE,DISC),
            ('fast',m,1/192,PRICE,DISC),('rapid',m,1/32,PRICE,DISC),('free',m,H0,.02,DISC),
            ('high',m,H0,.32,DISC),('myopic',m,H0,PRICE,.90),('coarse',Learner(tr,scale,200),H0,PRICE,DISC),
            ('fine',Learner(tr,scale,600),H0,PRICE,DISC)]:
        q=net if label=='base' else model.solve(h,fee,discount,kernels=nb if h==H0 and model is m else None)
        if label in ('slow','fast','rapid'):
            np.save(ROOT/(label+'.npy'),q)
        for scene in ['recover','stable','permanent','short']:
            test,_=run(model,d,scene,[(label,'adaptive',0.)],q,h=h,price=fee)
            series+=test
    save('sensitivity.csv',agg(series))
    print('sensitivity and matched controls complete')
if __name__=='__main__':
    audit()
