"""IP-free offline scoring: fixed actions and fixed policy choices are paired by object pair."""
from shared import *
from collections import defaultdict
fixed=['stop','repeatL','repeatR','matchL','matchR','standardL','standardR','both']
tasks=['sweep','pulse']
def main():
    for f in ['results/locked.sha256','results/held.sha256']:verify(f)
    demos=np.load('data/demo.npy');target=np.load('data/held.npy')
    selected=dict(np.load('results/locked.npz'))
    with np.load('results/branches.npz')as f:
        scored={k:losses(f[k],target,demos)for k in f.files}
    seedrows=[];summary=[];detail=[];diffs=[];primary=[];record={}
    for t,task in enumerate(tasks):
        for j,c in enumerate(price):
            store=defaultdict(list);rand=[]
            for key,allloss in scored.items():
                method,seed=key.rsplit('_',1)
                costless=allloss[:,t]
                netcost=costless+count*c
                a={m:np.full(B,n)for n,m in enumerate(fixed)}
                a.update({k.split('__')[1]:v[j,:,t] for k,v in selected.items() if k.startswith(key+'__')})
                a['oracle']=netcost.argmin(1)
                for mode,act in a.items():
                    reg=pulled(costless,act);n=count[act]
                    mat=np.stack([reg+n*c,reg,n],axis=1)
                    store[method,mode].append(mat)
                    if method=='future' and mode=='full':
                        rand.append((act,costless))
                    if mode=='full':
                        seedrows.append(dict(task=task,price=c,memory=method,seed=seed,total=mat[:,0].mean(),regret=reg.mean(),contacts=n.mean()))
                    if mode in ['full','margin','weak','noCmd','paths','forecast','permute','oracle'] and method=='future':
                        p=np.bincount(act,minlength=8)/B
                        detail.append(dict(task=task,price=c,mode=mode,seed=seed,**dict(zip(fixed,p))))
                if 'full'in a:
                    p=np.bincount(a['full'],minlength=8)/B
                    err=costless@p;num=np.full(B,count@p)
                    store[method,'random'].append(np.stack([err+c*num,err,num],axis=1))
            mean={k:np.mean(v,axis=0)for k,v in store.items()}
            for (method,mode),val in mean.items():
                u,w,n=val.mean(0)
                summary.append(dict(task=task,price=c,memory=method,mode=mode,total=u,regret=w,contacts=n,extraMs=160*n,rawRegret=w*demos[:,t].std()))
                if method=='future':
                    record[task+'_'+str(j)+'_'+mode]=val
            if j!=2:continue
            mat=np.random.default_rng(893514+t).multinomial(B,np.full(B,1/B),10000)/B
            chosen=mean['future','full'][:,0]
            assert len(rand)==3
            base=mat@chosen
            # Re-estimate random-action proportions within each bootstrap sample.
            rdraw=[]
            for act,r in rand:
                p=mat@np.eye(8)[act]
                rdraw.append(np.sum(p*(mat@r+count*c),axis=1))
            for (method,mode),val in mean.items():
                if method!='future' and mode not in ['full','stop','both']:continue
                if method=='future' and mode=='full':continue
                delta=val[:,0]-chosen
                if method=='future' and mode=='random':d=np.mean(rdraw,0)-base
                else:d=mat@delta
                lo,hi=np.quantile(d,[.025,.975])
                diffs.append(dict(task=task,memory=method,mode=mode,otherMinusFull=delta.mean(),low=lo,high=hi))
                if t==0 and method=='future' and mode in fixed+['random','margin','weak']:
                    lo,hi=np.quantile(d,[.025/11,1-.025/11])
                    primary.append(dict(reference=mode,otherMinusFull=delta.mean(),low=lo,high=hi,passed=lo>0))
    assert len(primary)==11
    rows('summary',summary);rows('seeds',seedrows);rows('actions',detail)
    rows('comparisons',diffs);rows('primary',primary)
    np.savez_compressed('results/paired.npz',**record)
    for r in summary:
        if r['price']==.04 and r['memory']=='future':
            print(r['task'],r['mode'],*(round(r[k],5)for k in ['total','regret','contacts']))
    print('primary result',all(r['passed'] for r in primary))
    for r in primary:print(r['reference'],*(round(r[k],5)for k in ['otherMinusFull','low','high']))
if __name__=='__main__':main()
