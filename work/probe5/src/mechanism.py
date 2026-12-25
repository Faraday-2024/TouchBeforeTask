"""Follow-up mechanism checks. Run from package root after experiment.py."""
import csv
import itertools
import numpy as np
from experiment import bank,Learner,generate,observation,run,H0,T,save,PRICE
from active import ROOT,sense,pack
from controller import Recheck

def export(m):
    net=np.loadtxt(ROOT/'policy.csv',delimiter=',',skiprows=1)[:,1:]
    assert np.allclose(net,m.solve(),atol=1.e-8,rtol=0)
    np.savez_compressed(ROOT/'controller.npz',act=m.act,pick=m.pick,net=net,scale=m.scale,lr=m.lr,
        target=m.edge,hazard=H0,**{'edges'+str(k):v for k,v in enumerate(m.bounds)})
    return net

def strict_events(m,tr):
    ix=np.tile(np.arange(len(tr)),48)
    v=sense(tr[ix][:,[3,4,5,9,10]],np.random.default_rng(4444))
    code=pack(v,m.bounds,1)
    y=(tr[ix][:,[6,8]]/m.scale).mean(1)
    b=(y[:,None]>=m.edge[code[:,0]]).sum(1)
    cnt=np.zeros((4,8,6),int)
    np.add.at(cnt,(code[:,0],code[:,1],b),1)
    return cnt,y,code,b

def mechanism(model,tr,net):
    ctrl=Recheck()
    hist,y,code,ybin=strict_events(model,tr)
    # Each pair sees the same input, probe and amount of time. Only the observed cost differs.
    examples=[]
    total=0
    for l,r in np.ndindex(4,4):
        ctrl.restart()
        action=ctrl.start(l,r)
        if not action.startswith('slide'):
            continue
        side=0 if action.endswith('_L') else 1
        m=(l,r)[side]
        for d in range(8):
            count=hist[m,d]
            if count.sum()<.01*hist[m].sum():
                continue
            for y0,y1 in itertools.combinations(np.where(count>=.03*count.sum())[0],2):
                ids=[np.flatnonzero((code[:,0]==m)&(code[:,1]==d)&(ybin==u)) for u in [y0,y1]]
                true=[float(np.median(y[u])) for u in ids]
                a,b=Recheck(),Recheck()
                for length in range(1,9):
                    if a.start(l,r)!=action or b.start(l,r)!=action:
                        break
                    if a.choose(d)!=(side,False) or b.choose(d)!=(side,False):
                        break
                    v=a.update(true[0]);w=b.update(true[1])
                    for left,right in np.ndindex(4,4):
                        cv,cw=int(np.rint(v*model.n)),int(np.rint(w*model.n))
                        if model.act[cv,left,right] or model.act[cw,left,right]:
                            continue
                        j=model.pick[cv,left,right,0]
                        if j!=model.pick[cw,left,right,0]:
                            continue
                        total+=1
                        c=(left,right)[j]
                        adv=np.interp([v,w],model.b,net[:,c])
                        if (adv[0]>1e-10)==(adv[1]>1e-10):
                            continue
                        examples.append(dict(length=length,left=l,right=r,read=d,action=action,selected=side,
                             low_bin=y0,high_bin=y1,low_cost=true[0],high_cost=true[1],
                             p_low=count[y0]/count.sum(),p_high=count[y1]/count.sum(),
                             next_left=left,next_right=right,next_selected=j,b_low=v,b_high=w,
                             net_low=adv[0],net_high=adv[1]))
    examples.sort(key=lambda row:row['length'])
    support=model.eligible>0
    p_interval=model.b[((net>1e-10)&support).any(1)]
    minimum=H0+(1-2*H0)*(.99*.05)/(.01+.99*.05)
    print('One observation lower bound',minimum,'last positive grid point',p_interval.max())
    assert minimum>p_interval.max()+1/model.n
    print('contrasts',total,'flips',len(examples),'shortest',examples[0]['length'] if examples else 'none')
    if examples:
        save('history_tests.csv',examples)
        for row in examples:
            for label in ('low','high'):
                ctrl.restart()
                for _ in range(row['length']):
                    assert ctrl.start(row['left'],row['right'])==row['action']
                    assert ctrl.choose(row['read'])==(row['selected'],False)
                    ctrl.update(row[label+'_cost'])
                assert ctrl.start(row['next_left'],row['next_right'])=='none'
                assert ctrl.choose()==(row['next_selected'],row['net_'+label]>1.e-10)

def replay(model,te,scale,net):
    n=8
    d=generate(te,scale,model,n,seed=73120)
    ctr=Recheck()
    out=[]
    for scene in ('stable','recover','short','noisy_stable'):
        x,z=observation(d,scene)
        result,_=run(model,d,scene,[('adaptive','adaptive',0.)],net,check=True)
        for j in range(n):
            ctr.restart()
            probes=audits=0
            loss=0.
            for t in range(T):
                items=x[t,j]
                a=ctr.start(items[0,0],items[1,0])
                reading=None
                if a!='none':
                    probes+=1
                    reading=items[int(a.endswith('_R')),1 if a.startswith('slide') else 2]
                choice,pay=ctr.choose(reading)
                audits+=pay
                ctr.update(z[t,j,choice],items[choice,1] if pay else None)
                truth=d['y'][t,j]
                loss+=truth[choice]-truth.min()
            score=(loss+PRICE*(probes+audits))/T
            err=abs(score-result[j]['total'])
            assert err<1.e-10 and audits==result[j]['audit_count'] and probes==result[j]['task']*T
            out.append(dict(scene=scene,rep=j,episodes=T,probes=probes,audits=audits,total=score,difference=err))
    print('isolated replay',len(out)*T,'max difference',max(z['difference'] for z in out))
    save('replay_check.csv',out)

if __name__=='__main__':
    tr,va,te,scale=bank()
    model=Learner(tr,scale)
    net=export(model)
    mechanism(model,tr,net)
    replay(model,te,scale,net)
