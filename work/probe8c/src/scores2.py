from shared import *
from collections import defaultdict
from score import tasks,fixed
primaryModes=['direct','directWeak','replayWeak','stop','random','paths']
def writefile(name,ls):
    with open('reuse/'+name+'.csv','x',newline='')as f:
        c=csv.DictWriter(f,fieldnames=list(ls[0]));c.writeheader();c.writerows(ls)
def run():
    verify('reuse/decisions.sha256');verify('reuse/held.sha256')
    pred=np.load('reuse/branches.npz');choice=dict(np.load('reuse/decisions.npz'))
    demo=np.load('data/demo.npy');actual=np.load('reuse/held.npy')
    table=[];records=[];paired=[];primary=[];vectors={};seedtable=[]
    for t,task in enumerate(tasks):
        for j,c in enumerate(price):
            allv=defaultdict(list);freq=[]
            for key in pred.files:
                seed=key.split('_')[1]
                reg=losses(pred[key],actual,demo)[:,t]
                acts={m:np.full(B,i)for i,m in enumerate(fixed)}
                acts.update({m.split('__')[0]:v[j,:,t].astype(int) for m,v in choice.items() if m.endswith('__'+key)})
                a=acts['replay'];one=count[a]==1
                acts['opposite']=np.array([0,2,1,4,3,6,5,7])[a]
                acts['matched']=np.where(one,3+(a-1)%2,a)
                acts['standard']=np.where(one,5+(a-1)%2,a)
                acts['repeated']=np.where(one,1+(a-1)%2,a)
                acts['oracle']=(reg+c*count).argmin(1)
                for m,index in acts.items():
                    r=pulled(reg,index)
                    n=count[index]
                    allv[m].append(np.column_stack([r+c*n,r,n]))
                    if m in ['direct','replay','replayWeak','directWeak','paths','forecast','noCmd','permute']:
                        records.append(dict(task=task,price=c,method=m,seed=seed,**dict(zip(fixed,np.bincount(index,minlength=8)/B))))
                        seedtable.append(dict(task=task,price=c,method=m,seed=seed,total=(r+c*n).mean(),contacts=n.mean(),regret=r.mean()))
                p=np.bincount(a,minlength=8)/B
                err=reg@p
                n=np.full(B,p@count)
                allv['random'].append(np.column_stack([err+c*n,err,n]))
                err=np.where(one,reg[:,1:7].mean(1),pulled(reg,a))
                allv['perPairRandom'].append(np.column_stack([err+c*count[a],err,count[a]]))
                allv['prestandard'].append(np.column_stack([reg[:,7],reg[:,7],np.zeros(B)]))
                freq.append((a,reg))
            av={m:np.mean(v,0)for m,v in allv.items()}
            for m,a in av.items():
                total,r,n=a.mean(0)
                table.append(dict(task=task,price=c,method=m,total=total,regret=r,contacts=n,extraMs=160*n,rawRegret=r*demo[:,t].std()))
            if j!=2:continue
            mat=np.random.default_rng(894628+t).multinomial(B,np.ones(B)/B,10000)/B
            full=av['replay'][:,0]
            base=mat@full
            draws=np.mean([np.sum((mat@np.eye(8)[a])*(mat@reg+c*count),axis=1)for a,reg in freq],0)
            for m,a in av.items():
                vectors[task+'_'+m]=a
                delta=a[:,0]-full
                d=draws-base if m=='random' else mat@delta
                lo,hi=np.quantile(d,[.025,.975])
                paired.append(dict(task=task,method=m,delta=delta.mean(),low=lo,high=hi))
                if t==0 and m in primaryModes:
                    lo,hi=np.quantile(d,[.025/6,1-.025/6])
                    primary.append(dict(method=m,delta=delta.mean(),lower=lo,upper=hi,passed=lo>0))
    assert len(primary)==6
    for name,ls in [('summary',table),('seeds',seedtable),('frequencies',records),('paired',paired),('primary',primary)]:writefile(name,ls)
    np.savez_compressed('reuse/per_pair.npz',**vectors)
    for r in table:
        if r['price']==.04:print(r['task'],r['method'],*(round(r[x],5)for x in ['total','regret','contacts']))
    print('primary passed?',all(r['passed']for r in primary))
    for r in primary:print(r['method'],*(round(r[k],5)for k in ['delta','lower','upper']))
if __name__=='__main__':run()
