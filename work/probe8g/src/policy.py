"""Evaluate one record at decision time. Neither comparison labels nor second measurement go to buy()."""
from core import *
def train_rule(z,y):
    a,b=z[:,0],z.reshape(len(z),-1)
    unit=abs(y).mean(0)
    assert np.all(unit>0) and len(a)%4==0
    p=np.empty_like(y);q=np.empty_like(y)
    kfold=np.repeat(np.arange(4),len(a)//4)
    for k in range(4):
        i=kfold!=k
        p[~i]=lin(a[i],y[i],1)(a[~i])
        q[~i]=lin(b[i],y[i],2)(b[~i])
    value=(penalty(y,p)-penalty(y,q))/unit
    gates=[lin(features(a,p[:,j]),value[:,j],10) for j in range(2)]
    return lin(a,y,1),lin(b,y,2),unit,gates,p/unit,value
def cutoff(margin,value,price):
    cut=np.r_[-1.,np.quantile(abs(margin),np.arange(1,10)/10),np.inf]
    buy=abs(margin[None,:])<=cut[:,None]
    net=(buy*(value[None,:]-price)).mean(1)
    chosen=np.flatnonzero(net>=net.max()-1e-12)[0]
    count=buy[chosen].sum()
    source=value[buy[chosen]].mean() if count else np.nan
    return cut[chosen],source,int(chosen),float(net[chosen])
def buy(model,first,price):
    one,_,unit,gate,oof,value=model
    firstgap=one(first);test=firstgap/unit
    score=np.stack([gate[j](features(first,firstgap[:,j]))for j in range(2)],1)
    rules=[cutoff(oof[:,j],value[:,j],price)for j in range(2)]
    return test,score,abs(test)<=np.array([r[0]for r in rules]),np.array(rules)
def reveal(model,full):return model[1](full.reshape(len(full),-1))/model[2]
def metrics(observed,est,delta,price,mis):
    n=len(observed);gas=observed.mean()
    better=np.maximum(delta,0);worse=np.maximum(-delta,0)
    return dict(rate=gas,fee=gas*price,pred=(observed*est).mean() if gas else 0.,
        recovered=(observed*better).mean(),introduced=(observed*worse).mean(),
        fixed=(observed&(delta>0)).mean(),broken=(observed&(delta<0)).mean(),
        unchanged=(observed&(delta==0)).mean(),net=(observed*(delta-price)).mean(),
        gross=(observed*delta).mean(),random_net=gas*(delta.mean()-price),
        wrong2_net=(observed*(mis-price)).mean())
def run():
    w,_=data();base=peaks(w);code=load('data/codes.npz')
    cache=load('data/decision.npz')['values']
    index={(int(r['fold']),int(r['first']),int(r['seed'])):i for i,r in enumerate(read('data/scenario.csv')) if r['method']=='future'}
    assert len(index)==180
    detail=[];sessions=[];forecasts=[];sources=[]
    for g,tr,te,src,dst in paired():
        k=g['fold'];assert np.array_equal(code['idx_'+str(k)],np.r_[tr.flatten(),te.flatten()])
        y=gap(base,src)
        for seed in SEEDS:
            for first in [0,1]:
                z=code[f'{k}.future.{seed}'].astype(float).reshape(120,2,8)[:,[first,1-first]]
                old=cache[index[k,first,seed]]
                m=train_rule(z[:96],y)
                a=z[96:,0]
                p,s,buying,rules=buy(m,a,.05)
                # Replace the rest of the test batch and change all second records.
                single=buy(m,a[:1],.05)
                for v,v1 in zip((p,s,buying),single[:3]):equal(v[:1],v1)
                out=reveal(m,z[96:])
                label=gap(base,dst)/m[2]
                for j,v in enumerate([label,p,out,s]):equal(old[:,:,j],v.T)
                e1=penalty(label,p);e2=penalty(label,out)
                delta=e1-e2
                tag=dict(**g,seed=seed,first=first)
                sessions.append(tag);forecasts.append(np.stack([label,p,out,s],axis=-1))
                sources.append(np.stack(m[-2:],axis=-1))
                for price in PRICES:
                    _,_,ask,rules=buy(m,a,price)
                    for j,task in enumerate(TASKS):
                        stop=e1[:,j].mean()
                        each=dict(**tag,price=price,task=task,stop=stop,always=e2[:,j].mean()+price,
                           oracle=np.minimum(e1[:,j],e2[:,j]+price).mean(),cutoff=rules[j,0],
                           decile=int(rules[j,2]),source_gain=rules[j,3])
                        for name,observed,est in [('old',s[:,j]>price,s[:,j]),('margin',ask[:,j],rules[j,1])]:
                            mtr=metrics(observed,est,delta[:,j],price,e1[:,j]-old[j,:,4])
                            cost=stop-mtr['net']
                            equal(cost,np.where(observed,e2[:,j]+price,e1[:,j]).mean())
                            equal(mtr['fixed']+mtr['broken']+mtr['unchanged'],mtr['rate'])
                            detail.append(dict(**each,rule=name,**mtr,cost=cost,random=stop-mtr['random_net'],wrong2=stop-mtr['wrong2_net']))
    assert len(detail)==3600
    names='cost stop always random wrong2 oracle rate fee pred recovered introduced fixed broken unchanged net gross source_gain'.split()
    save('results/purchases.csv',detail);save('results/purchase_index.csv',sessions)
    np.savez_compressed('results/purchase.npz',oof=np.stack(sources),test=np.stack(forecasts))
    by=aggregate(detail,['surface','task','rule','price'],names)
    save('results/purchase_surface.csv',by)
    save('results/purchase_seed.csv',aggregate(detail,['seed','task','rule','price'],names))
    summary=aggregate(by,['task','rule','price'],names)
    names2='pred recovered introduced fixed broken unchanged net gross'.split()
    for r in summary:
        for n in names2:r[n+'_per_buy']=r[n]/r['rate']if r['rate'] else np.nan
    save('results/purchase_summary.csv',summary)
    for r in summary:
        if r['price']==.05:print(r['task'],r['rule'],*[round(r[k],6)for k in ['cost','stop','always','random','rate','pred_per_buy','gross_per_buy','net_per_buy']])
    checks=[]
    for task in TASKS:
        sub=[r for r in by if r['task']==task and r['price']==.05]
        lookup={(r['surface'],r['rule']):r for r in sub}
        for ctrl in ['stop','always','old','random','old_random']:
            a=[r for r in sub if r['rule']=='margin']
            paired_delta=np.array([lookup[(r['surface'],'old')]['cost'if ctrl=='old'else'random']-r['cost']if ctrl in ('old','old_random')else r[ctrl]-r['cost'] for r in a])
            wins=int((paired_delta>1e-12).sum())
            checks.append(dict(task=task,control=ctrl,gain=paired_delta.mean(),wins=wins,passed=int(paired_delta.mean()>0 and (wins>=4 or ctrl in ('always','old_random')))))
    save('results/purchase_checks.csv',checks)
if __name__=='__main__':run()
