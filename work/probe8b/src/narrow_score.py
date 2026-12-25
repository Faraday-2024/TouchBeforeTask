from narrow_lookup import streams,split,np,Path
from collections import defaultdict
import csv
def write(name,rows):
    with open('narrow/'+name+'.csv','x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def run():
    rng=np.random.default_rng(882191)
    goal=np.load('narrow/work.npy')
    truth=goal[:,0]-goal[:,1]
    bank=np.load('data/outcomes.npz')['bank'][:64,3]
    choices=np.load('narrow/choice.npz')
    results=defaultdict(list);seeds=[]
    for key,z in streams():
        name,seed=key.rsplit('_',1)
        tr,g=split(z)
        x=tr[:64]-tr[:64].mean(0)
        beta=x.T@np.linalg.solve(x@x.T+.64*np.eye(64),bank-bank.mean())
        pred=(g[:,0,[1,3]]-g[:,1,[1,3]])@beta
        pred=np.column_stack([pred,pred.mean(1)])
        regret=.5*np.abs(truth[:,None])*(1.-np.sign(truth[:,None])*np.sign(pred))
        arr=np.column_stack([choices[key],regret])
        results[name].append(arr)
        for j,cond in enumerate(('friction','stiffness')):
            take=slice(j*768,(j+1)*768)
            seeds.append(dict(group=cond,method=name,seed=seed,conflict=arr[take,0].mean(),
                independent=arr[take,3].mean(),workShared=1-arr[take,7].mean()/(.5*abs(truth[take]).mean()),workDifferent=1-arr[take,8].mean()/(.5*abs(truth[take]).mean())))
    np.savez_compressed('narrow/components.npz',**{k:np.stack(v) for k,v in results.items()})
    write('seeds',seeds)
    summary=[];comparison=[];main=[]
    keys=list(results)
    tasks=['conflict','sameA','differentA','independent','twice','pairShared','pairIndependent','workShared','workIndependent','workTwice']
    for j,cond in enumerate(('friction','stiffness')):
        take=slice(j*768,(j+1)*768)
        mat=rng.multinomial(768,np.ones(768)/768,10000)/768
        blank=.5*abs(truth[take])
        d0=mat@blank
        values=np.stack([np.mean(v,0)[take]for v in results.values()])
        means=values.mean(1)
        draws=(mat@values.transpose(1,0,2).reshape(768,-1)).reshape(10000,len(keys),-1)
        draws[:,:,7:]=1-draws[:,:,7:]/d0[:,None,None]
        means[:,7:]=1-means[:,7:]/blank.mean()
        for m,k in enumerate(keys):
            for t,task in enumerate(tasks):
                lo,hi=np.quantile(draws[:,m,t],[.025,.975])
                summary.append(dict(group=cond,method=k,task=task,estimate=means[m,t],lower=lo,upper=hi,absoluteLoss=values[m,:,t].mean() if t>=7 else '',blind=blank.mean()if t>=7 else ''))
            if k=='future':
                lo,hi=np.quantile(draws[:,m,0],[.0125,.9875])
                main.append(dict(group=cond,accuracy=means[m,0],low=lo,high=hi,passes=hi<.5))
            for t,f in [(1,0),(2,0),(4,3),(5,6),(7,8),(9,8)]:
                lo,hi=np.quantile(draws[:,m,t]-draws[:,m,f],[.025,.975])
                comparison.append(dict(group=cond,method=k,base=tasks[t],other=tasks[f],delta=means[m,t]-means[m,f],low=lo,high=hi))
    write('primary',main);write('summary',summary);write('paired',comparison)
    for r in main:print(r)
    for c in ('friction','stiffness'):
        print(c,tasks)
        for k in keys:print(k,*(round(r['estimate'],4)for r in summary if r['method']==k and r['group']==c))
if __name__=='__main__':run()
