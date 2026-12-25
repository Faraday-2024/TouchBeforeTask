"""Does a deployable suspicion trigger retain the recovery benefit? New split."""
import time
import numpy as np
from active import bank,save,PRICE
from online import AgentBatch
from belief import MISS,Model6
from exact import Exact
from experiment import World,T
from extra import phases
from intervene import SCENES,REPS,set_scene
from analyze import read,col,paired,subset

CAL=682179
TEST=693290
PERIODS=[0,8,12,16,24,32,48,64,96,128,192,256,384]

def run(w,x,methods,score=False):
    ids=np.tile(np.arange(w.n),len(methods))
    n=len(ids)
    names=np.repeat([k for k,v in methods],w.n)
    period=np.repeat([v for k,v in methods],w.n)
    # One random phase per stream, scaled deterministically to each candidate period.
    offsets=np.floor(np.random.default_rng(w.seed+709).random(w.n)[ids]*period).astype(int)
    a=AgentBatch(x,n)
    trust=names=='trust'
    a.b[trust]=[1,0,0,0]
    fixed=(names=='fixed')|(names=='gated_fixed')
    gated=(names=='gate')|(names=='gated_fixed')|(names=='target')
    totals=np.zeros((n,6))
    record=np.zeros((T,n),np.int8)
    rr=np.arange(n)
    for t in range(T):
        belief=a.b.argmax(1)
        record[t]=belief
        suspected=(belief==1)|(belief==2)
        act=a.request(w.obs[t,ids,:,0])
        r=np.where(act==0,MISS,w.read[t,ids,(act>2).astype(int),(act-1)%2])
        sel=a.select(r)
        want=a.review()
        # No failure times, true status or evaluator outcomes enter these decisions.
        use=np.where(fixed,(period>0)&((t+offsets)%np.maximum(1,period)==0),want>=0)
        use&=(~gated)|suspected
        use&=~(trust|(names=='passive'))
        only=names=='target'
        channel=np.where(only&suspected,belief-1,a.best)
        use&=(~only)|((a.c<4)|(channel==(a.c<36).astype(int)))
        audit=np.where(use,channel,-1)
        extra=np.where(use,w.read[t,ids,sel,channel],MISS)
        a.observe(audit,extra,w.feedback[t,ids,sel])
        a.b[trust]=[1,0,0,0]
        regret=w.y[t,ids,sel]-w.y[t].min(1)[ids]
        loss=regret+PRICE*((act!=0).astype(float)+use)
        totals+=np.column_stack([loss,regret,act!=0,use,use&(channel==0),use&(a.c<4)])
    eligible=np.zeros(n,int)
    pre=np.zeros(n,int)
    success=np.zeros(n,int)
    held=np.zeros(n,int)
    if score:
        phase=phases(w)
        starts=(phase==3)&np.vstack([np.ones(w.n,bool),phase[:-1]!=3])
        for t,j in zip(*np.where(starts)):
            if t+150>T or not np.all(phase[t:t+150,j]==3): continue
            use=np.arange(j,n,w.n)
            before=(record[t-10:t,use]==w.state[t-1,j]).all(0)
            ok=record[t:t+150,use]==0
            after=np.lib.stride_tricks.sliding_window_view(ok,10,axis=0).all(-1).any(0)
            eligible[use]+=1
            pre[use]+=before
            success[use]+=before&after
            held[use]+=before&after&ok[-20:].all(0)
    out=[]
    for i in rr:
        l,r,task,pay,slide,two=totals[i]
        out.append(dict(scene=w.scene,method=names[i],period=period[i],rep=ids[i],loss=l/T,
                regret=r/T,task=int(task),audits=int(pay),slide=int(slide),two=int(two),
                eligible=eligible[i],pre=pre[i],success=success[i],held=held[i]))
    return out

def analyze():
    rows=read('gate')
    boot=np.random.default_rng(61852).integers(0,REPS,size=(20000,REPS))
    summary=[]
    pairs=[]
    for scene in SCENES:
        rs=subset(rows,scene=scene)
        data={}
        for name in sorted(set(r['method'] for r in rs)):
            d=subset(rs,method=name)
            assert np.array_equal(col(d,'rep'),np.arange(REPS))
            loss=col(d,'loss')
            data[name]=loss
            np.testing.assert_allclose(loss,col(d,'regret')+PRICE*(col(d,'task')+col(d,'audits'))/T,atol=1e-12,rtol=0)
            summary.append(dict(scene=scene,method=name,period=d[0]['period'],loss=loss.mean(),
                task=col(d,'task').mean(),audits=col(d,'audits').mean(),two=col(d,'two').mean(),
                eligible=int(col(d,'eligible').sum()),pre=int(col(d,'pre').sum()),
                success=int(col(d,'success').sum()),held=int(col(d,'held').sum())))
        for method in ['gate','target','info','gated_fixed']:
            for other in data:
                if method!=other:
                    pairs.append(dict(scene=scene,method=method,other=other,**paired(data[method],data[other],boot)))
    save('gate_summary.csv',summary)
    save('gate_pairs.csv',pairs)

def main():
    tr,va,te,scale=bank()
    m=Model6(tr,scale)
    x=Exact(m)
    w=World(va,m,scale,32,CAL)
    w.set_scene('mix')
    timed=['fixed','gated_fixed']
    rows=run(w,x,[(k,v) for k in timed for v in PERIODS])
    save('gate_cal.csv',rows)
    methods=[('trust',0),('passive',0),('info',0),('gate',0),('target',0)]
    for name in timed:
        scores=[col(subset(rows,method=name,period=v),'loss').mean() for v in PERIODS]
        methods.append((name,PERIODS[np.argmin(scores)]))
        print(name,scores,methods[-1],flush=True)
    w=World(te,m,scale,REPS,TEST)
    out=[]
    for scene in SCENES:
        set_scene(w,scene)
        d=run(w,x,methods,scene=='mix')
        out+=d
        print(scene,[(k,round(col(subset(d,method=k),'loss').mean(),6)) for k,_ in methods],flush=True)
    save('gate.csv',out)
    analyze()

if __name__=='__main__':
    main()
