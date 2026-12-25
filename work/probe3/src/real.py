"""Exploratory diagnostic, NOT a shake encoder. Codebooks may know the six candidates."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
from records import load,scale,TASKS
from study import save

def partitions(n,limit,prefix=(0,)):
    if n==len(prefix):
        yield prefix
    else:
        for code in range(min(limit,2+max(prefix))):
            yield from partitions(n,limit,prefix+(code,))

LEFT,RIGHT=np.triu_indices(6,1)
def matrices(bits):
    codes=np.array(list(partitions(6,2**bits)))
    assert len(codes)=={1:32,2:187}[bits]
    # For each partition, utility means within each bin, conditional on task and template.
    same=(codes[:,:,None]==codes[:,None,:]).astype(float)
    w=same/same.sum(2,keepdims=True)
    return w[:,LEFT]-w[:,RIGHT]

def payoff(y,policy):
    d=y[:,LEFT]-y[:,RIGHT]
    return 100*(policy*d[None]).sum((2,3))/np.abs(d).sum((1,2))

def optimal(w,y,future):
    # Task-dependent decoder, no template at write time in either condition.
    policy=np.sign(np.einsum('api,tik->atpk',w,y,optimize=True))
    now=payoff(y,policy)
    separate=now.argmax(0)
    common=now.mean(1).argmax()
    held=payoff(future,policy)
    def select(values):
        return (values[separate,[0,1]].mean(),values[common].mean())
    return *select(now),*select(held)

def utilities(targets,train,idx,trials):
    ys=[]
    for t in targets:
        anchor=t[train].mean(1)
        a=t[idx][:,list(trials)].mean(1)
        ys.append(-((a[:,None,:]-anchor[None])**2).mean(2))
    return np.array(ys)

def main(cache,dest):
    dest.mkdir(exist_ok=True,parents=True)
    mats={b:matrices(b) for b in (1,2)}
    out=[]
    for robot in ['Baxter','UR5']:
        obj,col,c,w,raw=load(cache,robot)
        for g in range(3):
            train=(c+w)%3!=g
            targets=[scale(raw[t],train) for t in TASKS]
            for colour in np.unique(col):
                idx=np.where((~train)&(col==colour))[0]
                assert len(idx)==6 and train.sum()==60
                for trials in combinations(range(5),3):
                    rest=sorted(set(range(5))-set(trials))
                    fit=utilities(targets,train,idx,trials)
                    futur=utilities(targets,train,idx,rest)
                    for b,mat in mats.items():
                        a,z,v,q=optimal(mat,fit,futur)
                        assert a>=z-1e-9 and a<=100.0001
                        out.append(dict(robot=robot,fold=g,colour=colour,
                          fit='t'+''.join(map(str,trials)),bits=b,oracle_early=a,oracle_late=z,
                          oracle_gap=a-z,held_early=v,held_late=q,held_gap=v-q))
                for mat in mats.values():
                    # Reversing the same utility cannot make the partition need to change.
                    check=optimal(mat,fit[[0,0]]*np.array([1,-1])[:,None,None],
                                  futur[[0,0]]*np.array([1,-1])[:,None,None])
                    assert np.allclose(check[::2],check[1::2])
    assert len(out)==600
    save(dest/'real_splits.csv',out)
    summary=[]
    for robot in ['Baxter','UR5']:
        for bits in (1,2):
            r=[z for z in out if z['robot']==robot and z['bits']==bits]
            groups={(z['fold'],z['colour']) for z in r}
            vals=[np.mean([z['held_gap'] for z in r if (z['fold'],z['colour'])==g]) for g in sorted(groups)]
            row=dict(robot=robot,bits=bits)
            for k in list(r[0])[5:]:
                row[k]=np.mean([z[k] for z in r])
            row.update(positive_groups=int((np.array(vals)>1e-9).sum()),
                       negative_groups=int((np.array(vals)<-1e-9).sum()),
                       min_group=min(vals),max_group=max(vals))
            summary.append(row)
            print(row)
    save(dest/'real_summary.csv',summary)

if __name__=='__main__':
    main(Path(sys.argv[1] if len(sys.argv)>1 else 'cache'),Path('results'))
