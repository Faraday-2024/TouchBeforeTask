"""Reproducible temporal evaluation. All decisions use past selected outcomes only."""
from pathlib import Path
import numpy as np
from active import save, bank, episodes, pack, outcome, PRICE
from belief import Learner,feedback,H0

T=3072
R=64
SCENES=['recover','stable','permanent','short','noisy_stable','noisy_short']
RATES=[0,.0025,.005,.01,.02,.04,.08,.16]
def generate(raw,scale,model,reps=R,seed=51300):
    obs,idx=episodes(raw,T*reps,seed)
    x=pack(obs,model.bounds,1).reshape(T,reps,2,3)
    y=outcome(raw,idx,scale,.5).reshape(T,reps,2)
    rng=np.random.default_rng(seed+1)
    # An independent donor bank, sampled from the same distribution of sensors and pads.
    donor=pack(episodes(raw,60000,seed+2)[0],model.bounds,1)
    null=np.zeros((T,reps,2),int)
    for k in range(4):
        ok=x[:,:,:,0]==k
        null[ok]=rng.choice(donor[donor[:,0]==k,1],ok.sum())
    t=np.arange(T)[:,None]
    onset=rng.integers(384,913,reps)
    offset=onset+rng.integers(600,1700,reps)
    rapid=np.zeros((T,reps),bool)
    for j in range(reps):
        start=rng.integers(12,64)
        while start<T:
            end=start+rng.integers(8,41)
            rapid[start:end,j]=True
            start=end+rng.integers(12,61)
    fault=dict(stable=np.zeros_like(rapid),permanent=t>=onset,recover=(t>=onset)&(t<offset),
        short=rapid,noisy_short=rapid,noisy_stable=np.zeros_like(rapid))
    # Noise is added only to learner feedback. Evaluator costs are unchanged.
    return dict(x=x,y=y,null=null,fault=fault,noise=rng.normal(size=y.shape),coin=rng.random((T,reps)),
          phase=rng.random(reps),onset=onset,offset=offset)

def observation(d,scene):
    x=d['x'].copy()
    x[:,:,:,1]=np.where(d['fault'][scene][:,:,None],d['null'],x[:,:,:,1])
    z=d['y']+(d['noise'] if scene.startswith('noisy') else 0.)
    return x,z

def quota(q,coin,phase):
    # Diagnostic controls receive the ex post number only. Allow 16 extra slots for deferral.
    n=T-16
    rank=np.argsort(np.argsort(coin[:n],axis=0),axis=0)
    random=rank<q
    t=np.arange(n)[:,None]
    regular=np.floor((t+1)*q/n+phase)>np.floor(t*q/n+phase)
    out=np.zeros((T,2,len(q)),bool)
    out[:n]=np.stack([random,regular],axis=1)
    assert np.all(out.sum(axis=0)==q)
    return out

def action(model,b,m,read):
    # read returns selected, task-related information only, never a second potential outcome.
    gi=np.rint(b*model.n).astype(int)
    a=model.act[gi,m[:,0],m[:,1]]
    d=read(a)
    side=model.pick[gi,m[:,0],m[:,1],d]
    owned=(a!=0)&((a-1)//2==side)
    got_slide=owned&(a%2==1)
    got_press=owned&(a%2==0)
    code=m[np.arange(len(b)),side]
    context=np.where(got_press,4+code*8+d,code)
    return a,d,side,got_slide,context

def run(model,d,scene,spec,net,h=H0,price=PRICE,matching=None,trace=False,check=False):
    # spec: list of (method, audit rule, rate). Share the sequence across all methods.
    x,obs=observation(d,scene)
    fault=d['fault'][scene]
    reps=x.shape[1]
    n=reps*len(spec)
    ix=np.tile(np.arange(reps),len(spec))
    r0=np.arange(n)
    b=np.full(n,.99)
    kind=np.repeat([s[1] for s in spec],reps)
    rate=np.repeat([s[2] for s in spec],reps)
    static=kind=='frozen'
    oracle=kind=='oracle'
    adaptive=kind=='adaptive'
    random=kind=='random'
    regular=kind=='regular'
    moving=np.where(kind=='nohazard',0.,h)
    phase=d['phase'][ix]
    due=np.zeros(n,int)
    if matching is not None:
        target=quota(matching,d['coin'],d['phase'])
    names=['regret','task','audits','free','brier','slide','press','false_low','hits','impaired']
    values=np.zeros((len(names),n))
    first=np.full(n,T,int)
    back=np.full(n,T,int)
    onset=d['onset'][ix]
    offset=d['offset'][ix]
    weekly=[]
    # A set of active points in every scenario is also checked for information isolation.
    for t in range(T):
        bad=fault[t,ix]
        b[oracle]=1.-bad[oracle]
        b[static]=1.
        m=x[t,ix,:,0]
        a,reading,side,free,c=action(model,b,m,lambda a:np.where(a==0,0,x[t,ix,(a-1)//2,1+(a-1)%2]))
        low=np.minimum((b*model.n).astype(int),model.n-1)
        w=b*model.n-low
        advantage=(1-w)*net[low,c]+w*net[low+1,c]
        audit=adaptive&(advantage>1.e-10)
        audit|=random&(d['coin'][t,ix]<rate)
        if matching is not None:
            due+=target[t].ravel()
        else:
            due+=regular&(np.floor((t+1)*rate+phase)>np.floor(t*rate+phase))
        audit=(audit|(due>0))&~free
        due-=(audit&(due>0))
        sample=np.where(free,reading,-1)
        # Read a new sensor value only when audit is purchased.
        take=np.flatnonzero(audit)
        sample[take]=x[t,ix[take],side[take],1]
        received=obs[t,ix,side]
        seen=free|audit
        bnew=feedback(model,b,c,sample,received,seen,moving)
        if check and t%157==0:
            assert not np.any(free&audit)
            blind=np.full((n,2,2),-1,int)
            hit=np.flatnonzero(a)
            blind[hit,(a[hit]-1)//2,(a[hit]-1)%2]=reading[hit]
            mask=np.full((n,2),np.nan)
            mask[r0,side]=received
            a2,d2,k2,f2,c2=action(model,b,m,lambda q:np.where(q==0,0,blind[r0,(q-1)//2,(q-1)%2]))
            assert np.array_equal(a2,a) and np.array_equal(side,k2)
            blind[take,k2[take],0]=sample[take]
            new=feedback(model,b,c2,blind[r0,k2,0],mask[r0,k2],f2|audit,moving)
            assert np.allclose(new,bnew)
        # Hidden variables used below only for scoring (and above solely by the labelled oracle).
        y=d['y'][t]
        loss=y[ix,side]-y.min(axis=1)[ix]
        sq=(b-(1.-bad))**2
        values[0]+=loss
        values[1]+=a!=0
        values[2]+=audit
        values[3]+=free
        values[4]+=sq
        values[5]+=a%2==1
        values[6]+=(a>0)&(a%2==0)
        values[7]+=(b<.2)&~bad
        values[8]+=(b<.2)&bad
        values[9]+=bad
        first=np.where((t>=onset)&(t<offset)&(b<.2)&(first==T),t,first)
        back=np.where((t>=offset)&(b>.8)&(back==T),t,back)
        if trace:
            for j,(name,rule,_) in enumerate(spec):
                if name in ('adaptive','no_audit','no_hazard') and scene in ('recover','stable'):
                    k=j*reps
                    weekly.append(dict(scene=scene,seed=0,method=name,t=t,bad=int(bad[k]),
                        health=b[k],memory_L=m[k,0],memory_R=m[k,1],task_read=a[k],side=side[k],
                        free=int(free[k]),candidate_net=advantage[k] if not free[k] else '',
                        audit=int(audit[k]),seen=int(seen[k]),health_next=bnew[k]))
        b=np.clip(bnew,1e-12,1-1e-12)
    if matching is not None:
        assert np.all(values[2].reshape(2,reps)==matching)
    rows=[]
    for k in range(n):
        item=dict(scene=scene,method=spec[k//reps][0],rep=ix[k],**dict(zip(names,values[:,k]/T)))
        item['total']=item['regret']+PRICE*item['task']+price*item['audits']
        item['audit_count']=int(values[2,k])
        item['detect']=int(first[k]<T) if scene=='recover' else ''
        item['delay_fail']=min(offset[k],first[k])-onset[k] if scene=='recover' else ''
        item['delay_back']=back[k]-offset[k] if scene=='recover' and first[k]<T else ''
        item['never_back']=int(back[k]==T) if scene=='recover' and first[k]<T else ''
        rows.append(item)
    return rows,weekly

def agg(rows):
    sums=[]
    for key in sorted(set((r['scene'],r['method']) for r in rows)):
        sub=[z for z in rows if (z['scene'],z['method'])==key]
        row=dict(scene=key[0],method=key[1])
        for name in list(rows[0])[3:]:
            data=[float(z[name]) for z in sub if z[name]!='']
            row[name]=np.mean(data) if data else ''
        sums.append(row)
    return sums

def tune(model,v,net):
    spec=[(k+'_'+str(r),k,r) for k in ['random','regular'] for r in RATES]
    # Independent calibration configurations and event histories.
    data,_=run(model,v,'recover',spec,net)
    values=agg(data)
    save('tuning.csv',values)
    best=[]
    for k in ('random','regular'):
        a=min((row for row in values if row['method'].startswith(k+'_')),key=lambda z:z['total'])
        best.append((k+'_tuned',k,float(a['method'].split('_')[-1])))
    print('calibration',best)
    return best

def main():
    tr,va,te,scale=bank()
    model=Learner(tr,scale)
    net=model.solve()
    save('policy.csv',[dict(prob=q,**{str(c):net[k,c] for c in range(36)}) for k,q in enumerate(model.b)])
    best=tune(model,generate(va,scale,model,reps=32,seed=50401),net)
    spec=[('adaptive','adaptive',0.),('no_audit','none',0.),('no_hazard','nohazard',0.),
          ('frozen','frozen',0.),('random02','random',.02),('period02','regular',.02),
          ('oracle','oracle',0.)]+best
    d=generate(te,scale,model)
    rows=[]
    paths=[]
    for scene in SCENES:
        a,path=run(model,d,scene,spec,net,trace=True,check=True)
        count=np.array([row['audit_count'] for row in a if row['method']=='adaptive'])
        b,_=run(model,d,scene,[('equal_random','quota',0.),('equal_period','quota',0.)],
                   net,matching=count)
        rows.extend(a+b)
        paths.extend(path)
        print(scene,[(z['method'],round(z['total'],5),round(z['audit_count'],1)) for z in agg(a+b)],flush=True)
    save('scores.csv',rows)
    save('summary.csv',agg(rows))
    save('paths.csv',paths)
    save('timeline.csv',[dict(rep=i,start=d['onset'][i],end=d['offset'][i]) for i in range(R)])

if __name__=='__main__':
    main()
