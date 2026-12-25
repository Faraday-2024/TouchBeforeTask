"""Exploratory checks written after the locked comparison. Run python audit.py --cache .."""
import study as s
import numpy as np
import argparse, itertools, csv
from pathlib import Path
from collections import defaultdict

def center(x):
    return x-x.mean(-1,keepdims=True)

def simple_codes(raw,train):
    sound=raw["shake","audio"]
    mechanical=np.concatenate([raw["shake",m] for m in ("effort","force")],axis=2)
    yield "one_mean",sound.mean(2,keepdims=True)
    yield "one_min",sound.min(2,keepdims=True)
    yield "hold_mean",raw["hold","audio"].mean(2,keepdims=True)
    yield "hold_audio",raw["hold","audio"]
    yield "grasp_audio",raw["grasp","audio"]
    for label,obs in (("audio",sound),("mechanical",mechanical),
                      ("delevel",np.concatenate((center(sound),mechanical),axis=2)),
                      ("repeat",np.concatenate((sound,mechanical),axis=2))):
        x=s.scale(obs,train)
        a=s.flat(x[train])
        op=np.linalg.solve(a.T@a+.1*len(a)*np.eye(a.shape[1]),a.T)
        p=s.projection(a,s.flat(s.other(x[train])),op,7)
        yield label+"7",s.write_memory(x,train,p)
        if label=="repeat":
            for size in (1,2):
                yield f"repeat{size}",s.write_memory(x,train,p[:,:size])
            for bits in (2,4):
                yield f"seven_{bits}bits",s.write_memory(x,train,p,bits=bits)
            yield "full",obs

def tasks(raw):
    y=raw["drop","audio"]
    yield "drop-audio",y
    yield "drop-mean",y.mean(2,keepdims=True)
    yield "drop-centered",center(y)
    yield "hold-force",raw["hold","force"]
    yield "hold-effort",raw["hold","effort"]

def evaluate(outputs,robot,pack):
    obj,color,c,w,raw=pack
    for fold in range(3):
        train=(c+w)%3!=fold
        i,j=np.nonzero(np.triu(color[~train,None]==color[~train][None,:],1))
        left,right=np.flatnonzero(~train)[np.array([i,j])]
        assert np.sum(w[left]==w[right])==15
        codes=dict(simple_codes(raw,train))
        codes["weight_known"]=np.repeat(np.eye(3)[w,None,:],5,axis=1)
        # Absolute object codes after weight-matched pair swaps have a well-defined
        # negative baseline because neither code can be traced by object ID.
        for task,obs in tasks(raw):
            y=s.scale(obs,train)
            goal=y[train].mean(1)
            actual=s.other(y[~train])
            audit={}
            for t in range(5):
                loss=s.dist(actual[:,t],goal)
                truth=loss[i]-loss[j]
                mats=[]
                for a,b in itertools.combinations([k for k in range(5) if k!=t],2):
                    rest=[k for k in range(5) if k not in (a,b,t)]
                    ma=s.dist(y[~train][:,[a,b]].mean(1),goal)
                    mb=s.dist(y[~train][:,rest].mean(1),goal)
                    mats.append(s.gstats(ma[i]-ma[j],mb[i]-mb[j]))
                audit[t]=truth
                outputs.append((robot,task,fold,"split",t,left,right,np.mean(mats,axis=0)))
            for m,z in codes.items():
                if task.startswith("hold") and m.startswith("hold"):
                    continue
                pred=s.readout(z,train,y,.1,False)
                for t in range(5):
                    diff=s.score_diff(pred[:,t],goal,(i,j))
                    outputs.append((robot,task,fold,m,t,left,right,s.gstats(diff,audit[t])))
        print("Audit",robot,fold,flush=True)

def summarize(out,results,packs):
    groups=defaultdict(list)
    pairs=[]
    for r,t,f,m,k,i,j,stats in results:
        obj,col,c,w,_=packs[r]
        groups[r,t,m].append((k,i,j,stats))
        for x,z,v in zip(i,j,stats):
            pairs.append((r,t,f,m,k,obj[x],obj[z],int(w[x]==w[z]),*v))
    s.table(out/"audit_pairs.csv","robot task fold memory trial left right same_weight accuracy regret random_regret ties minority",pairs)
    final=[]
    for (r,t,m),values in groups.items():
        obj,col,c,w,_=packs[r]
        i,j=np.hstack([a for _,a,_,_ in values]),np.hstack([b for _,_,b,_ in values])
        trial=np.concatenate([np.full(len(a),k) for k,a,_,_ in values])
        stats=np.vstack([st for *_,st in values])
        for subset,mask in (("all",i>=0),("equal",w[i]==w[j]),("different",w[i]!=w[j])):
            complete=s.metrics(stats[mask])
            by_trial=[s.metrics(stats[mask&(trial==k)])[3] for k in range(5)]
            by_color=[s.metrics(stats[mask&(col[i]!=cc)])[3] for cc in np.unique(col)]
            by_fold=[s.metrics(stats[mask&((c[i]+w[i])%3!=k)])[3] for k in range(3)]
            final.append((r,t,m,subset,mask.sum()//5,*complete,*by_trial,
                          min(by_color),max(by_color),min(by_fold),max(by_fold)))
    s.table(out/"audit.csv","robot task memory subset pairs accuracy_pct regret random_regret saved_pct ties_pct minority_pct trial0 trial1 trial2 trial3 trial4 leave_color_min leave_color_max leave_fold_min leave_fold_max",final)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,default=Path("."))
    ap.add_argument("--out",type=Path,default=Path("results"))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    packs={r:s.load(args.cache,r) for r in s.HASHES}
    outputs=[]
    for r,p in packs.items():
        evaluate(outputs,r,p)
    summarize(args.out,outputs,packs)

if __name__=="__main__":
    main()
