"""Explore repetition targets against the same frozen, shifted-action transfer test."""
from evaluate import N,standard,tasks,seeds,write,features
from pathlib import Path
import numpy as np,csv,hashlib
def run():
    checks=Path('results/repeat.sha256').read_text().splitlines()
    assert len(checks)==10
    for item in checks:
        digest,name=item.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    w=np.load('data/held.npz')['w'][:N];y=standard(w)
    new=np.load('data/new_held.npz')['w']
    pairs=list(csv.DictReader(open('results/fresh_pairs.csv')))
    l,r=np.array([(int(p['left']),int(p['right']))for p in pairs]).T
    delta=(new[l]-new[r])/w.std(0)
    den=np.abs(delta)*.5
    def scoring(arr):
        return dict(skill=1-arr.mean()/den.mean(),**dict(zip(tasks,1-arr.mean(0)/den.mean(0))))
    fresh=np.load('results/fresh.npz');repeat=np.load('results/repeated.npz')
    old=np.load('results/codes.npz');previous=np.load('results/fresh_losses.npz')
    sets={}
    for tmp in (fresh,repeat):
        for key in tmp.files:
            if key.endswith('_old'):continue
            method=key.rsplit('_',1)[0]
            train=tmp[key+'_old'] if key+'_old' in tmp else old[key][:N]
            sets.setdefault(method,[]).append((train[:N],tmp[key]))
    a=np.load('data/experience.npz')['x'][:N];b=np.load('data/new_x.npy')
    for k,v in features(np.concatenate([a,b.reshape(-1,160,6)])).items():
        if k in ['summary8','pca8']:sets[k]=[(v[:N],v[N:].reshape(768,2,-1))]
    rows=[];allrows=[];store={};details=[]
    for k,models in sets.items():
        result=[]
        for seed,(train,test) in enumerate(models):
            train=train.astype(float);test=test.astype(float)
            s=np.maximum(train.std(0),1.e-12)
            x=(train/s).reshape(40,64,-1)
            z=y.reshape(40,64,3)
            x=x-x.mean(1,keepdims=True);z=z-z.mean(1,keepdims=True)
            xt=x.transpose(0,2,1)
            beta=np.linalg.solve(xt@x+64*.01*np.eye(x.shape[-1]),xt@z)
            choice=np.einsum('pjd,bdt->bjpt',(test[l]-test[r])/s,beta)
            loss=den*(1-np.sign(delta)*np.sign(choice))
            result.append(loss)
            for p,cond in enumerate(['familiar','changed']):
                details.append(dict(method=k,seed=seeds[seed] if len(models)>1 else 0,condition=cond,**scoring(loss[0,p])))
        for p,cond in enumerate(['familiar','changed']):
            arr=np.mean(result,axis=0)[:,p]
            if k+'__'+cond in previous:
                assert np.allclose(arr[0],previous[k+'__'+cond]),k
            store[k,cond]=arr
            m=[scoring(v)for v in arr]
            allrows.extend(dict(method=k,condition=cond,block=i,**score)for i,score in enumerate(m))
            scores=np.array([q['skill']for q in m])
            row=dict(method=k,condition=cond,**m[0],mean40=scores.mean(),min40=scores.min(),max40=scores.max(),sd40=scores.std())
            rows.append(row)
            if cond=='changed' or k in ['exact','canonical','vary']:
                print(k,cond,*(round(row[j],4) for j in ['skill']+tasks+['mean40','min40','max40']))
    write('support_summary',rows);write('support',allrows);write('support_seeds',details)
    out=[];mat=np.random.default_rng(849302).multinomial(384,np.ones(384)/384,10000)/384
    for cond in ['familiar','changed']:
        for k in sets:
            if k=='future':continue
            d=store[k,cond]-store['future',cond]
            for j,t in enumerate(tasks+['skill']):
                u,v=(d[:,:,j],den[:,j]) if j<3 else (d.mean(2),den.mean(1))
                b=u.mean(1)/v.mean()
                lo,hi=np.quantile((mat@u[0])/(mat@v),[.025,.975])
                out.append(dict(base='future',other=k,condition=cond,task=t,delta=b[0],low=lo,high=hi,mean40=b.mean(),wins=int((b>0).sum())))
    write('support_paired',out)
if __name__=='__main__':run()
