"""Delayed choice from a frozen robot memory. Python >=3.10 and NumPy 2.x.
Run python study.py --cache PATH --out results
The cache contains data/ as in github.com/gtatiya/Implicit-Knowledge-Transfer.
The first run can fetch the four public, hash-checked files. Inputs are immutable.
"""
from __future__ import annotations
import os
for env in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[env]="1"
import argparse, csv, hashlib, io, pickle, platform, itertools, json
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
import numpy as np

REPO="https://raw.githubusercontent.com/gtatiya/Implicit-Knowledge-Transfer/612cbf9dad6e67627e5596c6242993fdd9ef8fde/"
FILES=("dataset_discretized.bin","dataset_metadata_discretized.bin")
HASHES={
    "Baxter": ("ed79313784178fc8ea7026ed142e9fe60a83ac7d97b1ec504965b6f913377784",
               "4d78263d7f686fa4dcec4e183095be79de1c2c1f9a388dc60f711aec2c2c70a1"),
    "UR5": ("6623dab83862b5ad3762458ae5a60cf7aed895510364040a25be088497b32a8b",
            "0902e789ff56dfbba479e6bd6e1c4f7a5439fd369d4d962d076e085e4b9e6570")}
OTHER=("grasp","pick","lower","push")
TASKS=(("hold","force"),("drop","audio"))
MODES=("audio","effort","force")
BUDGETS=(2,4,7,16)

class DataOnly(pickle.Unpickler):
    def find_class(self,module,name):
        if module=="numpy.core.multiarray" and name=="_reconstruct":
            from numpy import _core
            return _core.multiarray._reconstruct
        if module=="numpy" and name in ("dtype","ndarray"):
            return getattr(np,name)
        raise pickle.UnpicklingError((module,name))

def load(cache,robot):
    tmp=[]
    for f,expected in zip(FILES,HASHES[robot]):
        rel=f"data/{robot}_Dataset/3_Binary/{f}"
        p=cache/rel
        if p.exists():
            b=p.read_bytes()
        else:
            with urlopen(REPO+rel,timeout=120) as s:
                b=s.read()
        if hashlib.sha256(b).hexdigest()!=expected:
            raise ValueError(f"Digest mismatch for {rel}")
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(b)
        tmp.append(DataOnly(io.BytesIO(b)).load())
    data,meta=tmp
    names=sorted(meta["grasp"]["objects"])
    keep=[i for i,name in enumerate(names) if "-empty-" not in name]
    obj=np.array([names[i] for i in keep])
    color,content,weight=np.array([n.split("-") for n in obj]).T
    gram=np.array([int(w[:-1]) for w in weight])
    c=np.unique(content,return_inverse=True)[1]
    w=np.unique(gram,return_inverse=True)[1]
    assert len(names)==95 and len(obj)==90 and len(set(zip(color,c,w)))==90
    assert len(set(zip(c,w)))==18
    arr={}
    for act in ("shake",*OTHER,"hold","drop"):
        assert sorted(meta[act]["objects"])==names
        assert set(meta[act]["trials"])=={f"trial-{i}" for i in range(5)}
        for mode in MODES:
            x=np.stack([data[act][mode][i][0] for i in keep]).astype(float)
            assert x.shape[:2]==(90,5) and np.isfinite(x).all()
            arr[act,mode]=x
    return obj,color,c,w,arr

def scale(x,train):
    v=x[train]
    mu,sd=v.mean((0,1)),v.std((0,1))
    return (x-mu)/np.where(sd<1e-9,1.,sd)

def flat(a):
    return a.reshape(-1,a.shape[-1])

def other(a):
    return (a.sum(1,keepdims=True)-a)/4

def projection(x,y,op,k):
    # Reduced rank ridge fit on training objects only. Sample space SVD
    # for the part of target Gram with nonzero eigenvalues.
    w=op @ y
    s=(x@w).T@y
    eig,vec=np.linalg.eigh((s+s.T)*0.5)
    return w@vec[:,::-1][:,:k]

def write_memory(x,train,basis,bits=8):
    # Symmetric quantizer fitted on training folds only. One byte per coordinate.
    v=scale(x@basis,train)
    lim=(1<<(bits-1))-1
    return np.rint(np.clip(v/3.,-1,1)*lim).astype(np.int8)

def encoders(raw,train,c,w,reg,quick):
    # Keys for other actions never receive any test fold response.
    x=np.concatenate([scale(raw["shake",m],train) for m in MODES],axis=2)
    a=flat(x[train])
    op=np.linalg.solve(a.T@a+len(a)*reg*np.eye(a.shape[1]),a.T)
    def trainblock(b,m):
        z=raw[b,m][train]
        return scale(z,np.ones(len(z),bool))
    ys=[]
    for action in OTHER:
        z=np.concatenate([trainblock(action,m) for m in MODES],axis=2)
        ys.append(z)
    targets={"repeat":flat(other(x[train])),
             "cross":np.column_stack([flat(other(z)) for z in ys])}
    if not quick:
        # Budget check with one different outcome per behavior vs 4x4.
        targets["cross4"]=np.column_stack([flat(np.roll(z,-(j+1),1)) for j,z in enumerate(ys)])
        targets["matched"]=np.column_stack([flat(other(trainblock(*task)))/np.sqrt(raw[task].shape[-1]) for task in TASKS])
        labels=np.column_stack((np.eye(6)[c[train]],np.eye(3)[w[train]]))
        targets["label"]=np.repeat(labels-labels.mean(0),5,axis=0)
        yt=targets["cross"].reshape(train.sum(),5,-1)
        rng=np.random.default_rng(20261225)
        targets["shuffle"]=flat(yt[rng.permutation(len(yt))])
        yield "full",x
        yield "pca7",write_memory(x,train,np.linalg.eigh(a.T@a)[1][:,::-1][:,:7])
    for key,y in targets.items():
        sizes=BUDGETS if not quick and key in ("repeat","cross") else (7,)
        basis=projection(a,y,op,max(sizes))
        for d in sizes:
            yield key+str(d),write_memory(x,train,basis[:,:d])
        if not quick and key in ("repeat","cross"):
            yield key+"7float",x@basis[:,:7]

def dist(a,b):
    return np.maximum((a*a).sum(-1,keepdims=True)+(b*b).sum(-1)-2*a@b.T,0)/a.shape[-1]

def readout(z,train,target,reg,kernel):
    x=scale(z.astype(float),train)
    a,b=flat(x[train]),flat(x[~train])
    y=flat(other(target[train]))
    # Conditional expected response and optional second moment (diagnostic).
    v=np.column_stack((y,np.mean(y*y,axis=1)))
    u=v.mean(0)
    if kernel:
        d=dist(a,a)
        s=max(np.median(d[np.triu_indices(len(d),1)]),1.e-12)
        sol=np.linalg.solve(np.exp(-d/s)+.01*len(a)*np.eye(len(a)),v-u)
        pred=np.exp(-dist(b,a)/s)@sol+u
    else:
        sol=np.linalg.solve(a.T@a+reg*len(a)*np.eye(a.shape[1]),a.T@(v-u))
        pred=b@sol+u
    return pred.reshape((~train).sum(),5,-1)

def score_diff(pred,templates,idx,kind="nearest"):
    i,j=idx
    if kind=="no_goal":
        templates=np.zeros_like(templates)
    loss=dist(pred[:,:-1],templates)
    if kind=="risk":
        loss+=pred[:,-1:]-np.mean(pred[:,:-1]**2,1,keepdims=True)
    return loss[i]-loss[j]

def gstats(pred,truth):
    # Positive truth means object j is better. A coin flip has expected
    # regret 0.5*abs(truth). Positive margin favors the right choice.
    sign=np.sign(pred)
    won=(1+sign*np.sign(truth))*.5
    regret=(np.abs(truth)-sign*truth)*.5
    assert np.min(regret)>-1e-10
    return np.column_stack((won.mean(1),regret.mean(1),np.abs(truth).mean(1)*.5,
                            (sign==0).mean(1),np.minimum((sign>0).mean(1),(sign<0).mean(1))))

def submit(out,key,ij,task,pred,true):
    stats=gstats(pred,true)
    assert np.isfinite(stats).all()
    out.append((key,ij,task,stats))

def fold(rows,detail,robot,pack,split,group,train,reg):
    obj,color,c,w,raw=pack
    if split=="combo":
        assert not (set(zip(c[train],w[train])) & set(zip(c[~train],w[~train])))
    idx=np.nonzero(np.triu(color[~train,None]==color[~train][None,:],1))
    assert len(idx[0])==(75 if split=="combo" else 153)
    global_ij=np.flatnonzero(~train)[np.array(idx)]
    quick=split!="combo" or reg!=.1
    stored=dict(encoders(raw,train,c,w,reg,quick))
    assert all(z.dtype==np.int8 and z.shape[2]==7 for m,z in stored.items() if m.endswith("7"))
    for task in TASKS:
        name="-".join(task)
        target=scale(raw[task],train)
        templates=target[train].mean(1)
        # Alternate test trials appear only as scoring outcomes.
        truth=[]
        for j in range(5):
            mat=dist(other(target[~train])[:,j],templates)
            truth.append(mat[idx[0]]-mat[idx[1]])
        head=(robot,split,group,reg,name)
        def add(method,reader,trial,values,actual=None):
            key=(*head,method,reader,trial)
            submit(rows,key,global_ij,name,values,truth[trial] if actual is None else actual)
            if not quick and reader=="linear" and trial==0 and method in ("repeat7","cross7","matched7","full"):
                detail.append((key,global_ij,np.flatnonzero(train),values,truth[trial]))
        if not quick:
            # Two disjoint halves of the four scoring trials, same references.
            seg=target[~train]
            u=dist(seg[:,1:3].mean(1),templates)
            v=dist(seg[:,3:5].mean(1),templates)
            add("split_half","check",0,u[idx[0]]-u[idx[1]],v[idx[0]]-v[idx[1]])
            add("coin","linear",0,np.zeros_like(truth[0]))
            # Privileged weight and content one-hot at test time as controls.
            for key,label in (("weight_known",np.eye(3)[w]),("content_known",np.eye(6)[c]),
                              ("both_known",np.column_stack([np.eye(3)[w],np.eye(6)[c]]))):
                stored[key]=np.repeat(label[:,None,:],5,axis=1)
        for method,z in stored.items():
            core=method in ("full","repeat7","cross7","matched7","pca7","label7")
            y=readout(z,train,target,reg,False)
            for t in range(5 if core and not quick else 1):
                add(method,"linear",t,score_diff(y[:,t],templates,idx))
            if core and not quick:
                for reader in ("risk","no_goal"):
                    add(method,reader,0,score_diff(y[:,0],templates,idx,reader))
                yk=readout(z,train,target,reg,True)
                add(method,"rbf",0,score_diff(yk[:,0],templates,idx))
                # Match pair scores to an unrelated memory assignment, deterministic
                # exact expectation over all permutations is the coin baseline.
    print(robot,split,group,reg,len(stored),flush=True)

def metrics(x):
    acc,regret,coin,tie,change=x.mean(0)
    return [acc*100,regret,coin,100*(1-regret/coin),tie*100,change*100]

def table(path,head,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        d=csv.writer(f)
        d.writerow(head.split())
        for row in rows:
            d.writerow([("%.10g"%x if isinstance(x,(float,np.floating)) else x) for x in row])

def summarize(out,rows,pack,detail):
    groups=defaultdict(list)
    pairs=[]
    for key,ij,_,stats in rows:
        r,s,g,reg,t,m,reader,trial=key
        obj,col,c,w,_=pack[r]
        groups[(r,s,reg,t,m,reader,trial)].append((ij,stats))
        for i,j,v in zip(*ij,stats):
            pairs.append((*key,obj[i],obj[j],int(w[i]==w[j]),int(c[i]==c[j]),*v))
    table(out/"pairs.csv","robot split fold reg task memory reader trial left right same_weight same_content accuracy regret random_regret ties minority",pairs)
    del pairs
    results=[]
    for k,blocks in groups.items():
        stats=np.vstack([b[1] for b in blocks])
        results.append((*k,len(stats),*metrics(stats)))
    table(out/"scores.csv","robot split reg task memory reader trial pairs accuracy_pct regret random_regret saved_pct ties_pct minority_pct",results)
    # Raw signed differences per template for audits.
    def get_queries():
        for key,ij,temp,pred,true in detail:
            obj=pack[key[0]][0]
            for pair,(i,j) in enumerate(zip(*ij)):
                for q,k in enumerate(temp):
                    yield (*key,obj[i],obj[j],obj[k],pred[pair,q],true[pair,q])
    table(out/"queries.csv","robot split fold reg task memory reader trial left right reference predicted_delta observed_delta",get_queries())
    ab=[]
    for r in HASHES:
        obj,col,c,w,_=pack[r]
        for action,mode in TASKS:
            t=action+"-"+mode
            def collect(name,reader="linear",trial=0):
                blocks=groups[r,"combo",.1,t,name,reader,trial]
                return np.hstack([b[0] for b in blocks]),np.vstack([b[1] for b in blocks])
            ij,repeat=collect("repeat7")
            i,j=ij
            for a,b,reader1,reader2 in [
                ("cross7","repeat7","linear","linear"),("cross7","repeat7","rbf","rbf"),
                ("repeat7","pca7","linear","linear"),("matched7","repeat7","linear","linear"),
                ("repeat7","repeat7","linear","no_goal"),("cross7","cross7","linear","no_goal"),
                ("repeat7","full","linear","linear")]:
                base,x=collect(a,reader1)
                alt,y=collect(b,reader2)
                assert np.array_equal(base,alt) and np.allclose(x[:,2],y[:,2])
                def gain(mask):
                    return 100*(y[mask,1].sum()-x[mask,1].sum())/x[mask,2].sum()
                # These perturbations do not refit the encoders. The ranges
                # describe sensitivity and are not inferential confidence intervals.
                color_vals=[gain(col[i]!=cc) for cc in np.unique(col)]
                fold_vals=[gain(((c[i]+w[i])%3)!=g) for g in range(3)]
                both=np.arange(len(i))
                vals=[gain(both),min(color_vals),max(color_vals),min(fold_vals),max(fold_vals),gain(w[i]==w[j]),gain(w[i]!=w[j])]
                ab.append((r,t,a,b,reader1,reader2,*vals))
    table(out/"contrasts.csv","robot task new ref new_head ref_head saved_delta_pp leave_color_min leave_color_max leave_fold_min leave_fold_max equal_weight_pp different_weight_pp",ab)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=Path("."))
    ap.add_argument("--out",type=Path,default=Path("results"))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    print(platform.python_version(),np.__version__,flush=True)
    rows,detail=[],[]
    pack={name:load(args.cache,name) for name in HASHES}
    for name,part in pack.items():
        obj,col,c,w,_=part
        for split,folds,regs in [("combo",(c+w)%3,(.1,.01,1.)),("color",col,(.1,))]:
            for reg,g in itertools.product(regs,np.unique(folds)):
                fold(rows,detail,name,part,split,g,folds!=g,reg)
    summarize(args.out,rows,pack,detail)
    print("Completed",args.out.resolve(),flush=True)

if __name__=="__main__":
    main()
