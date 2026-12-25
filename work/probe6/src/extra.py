"""Post-main comparisons. New tapes. Equally tuned four/eight-state factorial check."""
import time
import numpy as np
from active import ROOT,bank,save,PRICE
from experiment import World,Model6,CV,R,T,CONFIG,MISS
from analyze import read,col,subset,series,paired
from exact import Exact,decide

VALID=631009
TEST=631909
STAGES=['initial','sensor','noisy','early_recovery','later_recovery','after_noise']
def phases(w):
    line=w.state
    phase=np.zeros_like(line)
    last=np.zeros(w.n,int)
    age=np.zeros(w.n,int)
    for t,s in enumerate(line):
        age=np.where(s>0,0,age+1)
        last=np.where(s>0,s,last)
        phase[t]=np.where(s==4,2,np.where(s!=0,1,np.where(last==4,5,np.where(last==0,0,np.where(age<=150,3,4)))))
    return phase

def simulate(x,w,policies,phase=None,forced=None):
    n=w.n
    m=x.m
    ids=np.tile(np.arange(n),len(policies))
    size=len(ids)
    rr=np.arange(size)
    names=np.repeat([p[0] for p in policies],n)
    weights=np.repeat([p[1] for p in policies],n)
    b=np.tile(x.prior,(size,1))
    trust=names=='trust'
    b[trust]=0
    b[trust,0]=1
    force=(weights<0)
    direct_value=names=='direct_value'
    table=(names=='info')|(names=='value')
    info=(weights>0)&(~table)&(~direct_value)
    totals=np.zeros((size,9))
    records=np.zeros((size,6,5))
    schedule=np.zeros((T,size),bool)
    assert (not x.eight) or (not table.any() and not direct_value.any())
    for t in range(T):
        mem=w.obs[t,ids,:,0]
        q=x.marginal(b)
        action=m.probe(q,mem)
        pad=(action>2).astype(int)
        k=(action-1)%2
        sensed=np.where(action>0,w.read[t,ids,pad,k],MISS)
        pick,c=m.choose(q,mem,action,sensed)
        code=mem[rr,pick]
        gain=np.zeros((size,2))
        if info.any():
            gain[info]=x.information(b[info],c[info])
        if direct_value.any():
            gain[direct_value]=x.exact_cost(b[direct_value],c[direct_value])
        if table.any():
            raw=m.values(b[table],c[table])
            gain[table]=np.where((names[table]=='info')[:,None],raw[:,:,1],raw[:,:,0])
        audit,_=decide(gain,c,weights)
        if forced is not None:
            coin=np.where(c<4,w.which[t,ids],(c<36).astype(int))
            audit[force]=np.where(forced[t],coin[force],-1)
        pay=audit>=0
        schedule[t]=pay
        known=(action!=0)&(pad==pick)
        assert not np.any(known&(k==audit))
        slide=np.where(audit==0,w.read[t,ids,pick,0],np.where(known&(k==0),sensed,MISS))
        press=np.where(audit==1,w.read[t,ids,pick,1],np.where(known&(k==1),sensed,MISS))
        fb=w.feedback[t,ids,pick]
        new=x.learn(b,code,slide,press,fb)
        new[trust]=b[trust]
        # Everything below this line is for the evaluator.
        pred=x.index[b.argmax(1)]
        regret=w.y[t,ids,pick]-w.y[t].min(1)[ids]
        loss=regret+PRICE*((action>0).astype(float)+pay)
        state=w.state[t,ids]
        novel=(state==3)|(state>=5)
        stable=novel&w.aged[t,ids]
        correct=pred==state
        false=(pred&3)!=0
        totals+=np.column_stack([loss,regret,action!=0,pay,pay&(c<4),stable,
                stable&correct,stable&false,stable&(action!=0)])
        if phase is not None:
            records[rr,phase[t,ids]]+=np.column_stack([np.ones(size),loss,~correct,pay,false])
        b=new
    e=[]
    d=[]
    for i in range(size):
        key=dict(scene=w.scene,method=names[i],param=weights[i],rep=ids[i])
        loss,regret,task,paid,two,late,corr,alarm,active=totals[i]
        e.append(dict(**key,loss=loss/T,regret=regret/T,task=int(task),audits=int(paid),two=int(two),
                      composite=int(late),identified=int(corr),suspect=int(alarm),probed=int(active)))
        if phase is not None:
            for j,label in enumerate(STAGES):
                count,l,err,paid,alarms=records[i,j]
                d.append(dict(**key,stage=label,steps=int(count),contribution=l/T,errors=int(err),
                              audits=int(paid),alarms=int(alarms)))
    return e,d,schedule

def benchmark(x,w,grid,tag,phase):
    e,d,time=simulate(x,w,grid,phase)
    for control in ([tag,'info'] if tag=='four' else [tag]):
        orig=[p[0] for p in grid].index(control)
        sched=time[:,orig*w.n:(orig+1)*w.n]
        regular=np.diff(np.arange(T+1)[:,None]*sched.sum(0)//T,axis=0)>0
        forced=np.column_stack([sched,regular])
        e2,d2,t2=simulate(x,w,[(control+'_same',-1),(control+'_periodic',-1)],phase,forced)
        assert np.array_equal(t2,forced) and np.array_equal(sched.sum(0),regular.sum(0))
        e+=e2
        d+=d2
    return e,d

def main():
    t0=time.time()
    tr,va,te,scale=bank()
    model=Model6(tr,scale)
    v=World(va,model,scale,CV,VALID)
    v.set_scene('mix')
    xs={'four':Exact(model),'eight':Exact(model,True)}
    calibration=[]
    chosen={}
    for label,x in xs.items():
        grid=[(label+'_'+str(i),h) for i,h in enumerate([0]+CONFIG['info'])]
        e,_,_=simulate(x,v,grid)
        calibration+=e
        scores=[col(subset(e,method=p[0]),'loss').mean() for p in grid]
        chosen[label]=grid[np.argmin(scores)][1]
        print(label,scores,'chosen',chosen[label],flush=True)
    save('challenge_cal.csv',calibration)
    old={r['method']:float(r['param']) for r in read('locked')}
    world=World(te,model,scale,R,TEST)
    episodes=[]
    details=[]
    for scene in ['mix','stable','both','overlap']:
        world.set_scene(scene)
        phase=phases(world) if scene=='mix' else None
        for label,x in xs.items():
            grid=[(label,chosen[label]),(label+'_passive',0)]
            if label=='four':
                grid+=[('trust',0),('info',old['info']),('value',old['value'])]
                if scene=='mix': grid+=[('direct_value',old['value']),('direct_info',old['info'])]
            if scene=='mix':
                e,d=benchmark(x,world,grid,label,phase)
            else:
                e,d,_=simulate(x,world,grid)
            episodes+=e
            details+=d
            print(scene,label,[(p[0],round(col(subset(e,method=p[0]),'loss').mean(),6)) for p in grid],flush=True)
    save('challenge.csv',episodes)
    save('challenge_phase.csv',details)
    report()
    print('seconds',time.time()-t0)

def report():
    e=read('challenge')
    d=read('challenge_phase')
    pairs=[]
    sums=[]
    stages=[]
    boot=np.random.default_rng(60613).integers(0,R,size=(20000,R))
    for scene in ['mix','stable','both','overlap']:
        rs=subset(e,scene=scene)
        data={}
        for method in sorted(set(r['method'] for r in rs)):
            group=subset(rs,method=method)
            data[method]=loss=series(group)
            num=col(group,'composite').sum()
            np.testing.assert_allclose(loss,col(group,'regret')+PRICE*(col(group,'task')+col(group,'audits'))/T,atol=1e-11,rtol=0)
            sums.append(dict(scene=scene,method=method,param=group[0]['param'],loss=loss.mean(),
                task=col(group,'task').mean(),audits=col(group,'audits').mean(),two=col(group,'two').mean(),
                recall=col(group,'identified').sum()/num if num else '',
                alarm=col(group,'suspect').sum()/num if num else '',
                active=col(group,'probed').sum()/num if num else ''))
            if scene=='mix':
                block=subset(d,method=method)
                assert col(block,'steps').sum()==R*T
                parts=[]
                for key in STAGES:
                    v=subset(block,stage=key)
                    contribution=series(v,'contribution')
                    parts.append(contribution)
                    total=col(v,'steps').sum()
                    passive=series(subset(d,stage=key,method='four_passive'),'contribution')
                    gap=passive-contribution
                    lo,hi=np.quantile(gap[boot].mean(1),[.025,.975])
                    stages.append(dict(method=method,stage=key,steps=int(total),errors=col(v,'errors').sum()/total,
                        alarms=col(v,'alarms').sum()/total,paid_per_1000=1000*col(v,'audits').sum()/total,
                        contribution=contribution.mean(),saving=gap.mean(),lo=lo,hi=hi))
                np.testing.assert_allclose(np.sum(parts,0),loss,atol=1e-12)
        for target in ['value','info','four','eight','eight_passive','direct_value','direct_info']:
            if target not in data: continue
            for other in ['four','eight_passive','four_passive','trust','value','info',target+'_same',target+'_periodic']:
                if target==other or other not in data: continue
                pairs.append(dict(scene=scene,method=target,other=other,**paired(data[target],data[other],boot)))
    save('challenge_summary.csv',sums)
    save('challenge_pairs.csv',pairs)
    save('phase_summary.csv',stages)

if __name__=='__main__':
    main()
