"""Exploratory test of a single shake writing a code on completely held-out containers."""
from pathlib import Path
import sys
import numpy as np
from records import load,scale,TASKS,MODES
from study import kmeans,nearest,save

def utility(x,ref):
    u=(x.sum(1,keepdims=True)-x)/4
    return -np.maximum(0, (u*u).sum(2,keepdims=True)+(ref*ref).sum(1)-2*u@ref.T)/x.shape[-1]

def fit(only_train,shake_train,shake_test):
    table=[]
    for act in TASKS:
        z=only_train[act]
        u=utility(z,z.mean(1))
        v=u.mean(1)
        scale_factor=np.abs(v[:,None]-v[None,:]).mean()
        table.append(u/scale_factor)
    y=np.stack(table,2).reshape(300,120)
    mu=y.mean(0)
    a=shake_train.reshape(300,-1)
    b=shake_test.reshape(150,-1)
    g=a.T@a
    rhs=a.T@(y-mu)
    forecasts={reg:b@np.linalg.solve(g+reg*len(a)*np.eye(len(g)),rhs)+mu
               for reg in (.01,.1,1.)}
    assert all(np.isfinite(u).all() for u in forecasts.values())
    return y,forecasts

def write(y,forecasts,b,seed):
    # A single common symbol or, for early cues, one symbol conditional on the requested task.
    def book(s):
        return kmeans(y[:,s],2**b,seed)[0]
    both=book(slice(None))
    separate=[book(slice(i*60,(i+1)*60)) for i in range(2)]
    for reg,x in forecasts.items():
        code=nearest(x,both)[0]
        assert code.max()<2**b
        late=both[code]
        early=[]
        for i,c in enumerate(separate):
            key=nearest(x[:,i*60:(i+1)*60],c)[0]
            assert key.max()<2**b
            early.append(c[key])
        yield reg,'late',late
        yield reg,'early',np.column_stack(early)

def score(records,robot,fold,colors,target,reg,b,seed,name,pred):
    p=pred.reshape(30,5,2,60)
    left,right=np.triu_indices(30,1)
    same=colors[left]==colors[right]
    l,r=left[same],right[same]
    assert len(l)==75
    d=target[l]-target[r]
    choice=np.sign(p[l]-p[r])
    for t in range(2):
        for j in range(5):
            dif=d[:,j,t]
            a=choice[:,j,t]
            win=(dif*a).sum()
            den=np.abs(dif).sum()
            records.append(dict(robot=robot,fold=fold,reg=reg,bits=b,seed=seed,mode=name,trial=j,
                                task=TASKS[t][0],signed=win,absolute=den,ties=(a==0).sum(),
                                strict_wrong=(a*dif<0).sum(),queries=a.size))

def main(cache,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for robot in ['Baxter','UR5']:
        obj,col,c,w,raw=load(cache,robot)
        for fold in range(3):
            train=(c+w)%3!=fold
            shake=np.concatenate([scale(raw['shake',m],train) for m in MODES],axis=-1)
            # Train-only slicing before this function sees any task outcomes.
            train_data={t:scale(raw[t][train],np.ones(60,dtype=bool)) for t in TASKS}
            y,f=fit(train_data,shake[train],shake[~train])
            targets=np.stack([utility(scale(raw[t],train)[~train],train_data[t].mean(1))
                              for t in TASKS],2)
            for reg,p in f.items():
                score(rows,robot,fold,col[~train],targets,reg,0,0,'float',p)
            for b in [1,2,4]:
                for seed in [21,22,23]:
                    for reg,name,p in write(y,f,b,seed):
                        score(rows,robot,fold,col[~train],targets,reg,b,seed,name,p)
    save(dest/'unseen_splits.csv',rows)
    summary=[]
    keys=sorted({(a['robot'],a['reg'],a['bits'],a['seed'],a['mode']) for a in rows})
    for key in keys:
        group=[a for a in rows if (a['robot'],a['reg'],a['bits'],a['seed'],a['mode'])==key]
        assert len(group)==30
        g=[]
        for t,m in TASKS:
            r=[a for a in group if a['task']==t]
            assert sum(v['queries'] for v in r)==67500
            g.append(100*sum(v['signed'] for v in r)/sum(v['absolute'] for v in r))
        summary.append(dict(zip(['robot','reg','bits','seed','mode','hold','drop','avg'],(*key,*g,np.mean(g)))))
    save(dest/'unseen.csv',summary)

if __name__=='__main__':
    main(Path(sys.argv[1] if len(sys.argv)>1 else 'cache'),Path('results'))
