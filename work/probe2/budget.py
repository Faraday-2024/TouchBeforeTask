"""What does a task cue before writing buy at fixed bit rate? Post-hoc design."""
import study as s
import argparse, itertools, csv
from pathlib import Path
import numpy as np
from collections import defaultdict

def quantize(z,train,bits):
    if not bits:
        return np.zeros(z.shape,dtype=np.uint16),np.array([0.])
    cuts=np.quantile(z[train],np.arange(1,2**bits)/2**bits)
    code=np.searchsorted(cuts,z,side="right").astype(np.uint16)
    counts=np.bincount(code[train].ravel(),minlength=2**bits)
    sums=np.bincount(code[train].ravel(),weights=z[train].ravel(),minlength=2**bits)
    means=sums/np.maximum(1,counts)
    if np.any(counts==0):
        ok=np.flatnonzero(counts)
        means=np.interp(np.arange(len(means)),ok,means[ok])
    return code,means

def packcode(u,v,train,a,b):
    # Explicitly write and then read the object code. Quantiles and
    # centroids are shared among all objects and fitted on training rows only.
    ca,ma=quantize(u,train,a)
    cb,mb=quantize(v,train,b)
    assert a+b<=16 and np.max(ca)<2**a and np.max(cb)<2**b
    code=(ca.astype(np.uint32)*(2**b)+cb)
    assert np.max(code)<2**(a+b)
    code=code.astype(np.uint8 if a+b<=8 else np.uint16)
    ca2=code.astype(np.uint32)//(2**b)
    cb2=code.astype(np.uint32)%(2**b)
    assert np.array_equal(ca2,ca) and np.array_equal(cb2,cb)
    return code,np.stack([ma[ca2],mb[cb2]],axis=2)

def recover(x,train):
    x=s.scale(x,train)
    a=s.flat(x[train])
    op=np.linalg.solve(a.T@a+len(a)*.1*np.eye(a.shape[1]),a.T)
    w=s.projection(a,s.flat(s.other(x[train])),op,2)
    return x@w

def encode(raw,train):
    a=raw["shake","audio"]
    b=np.concatenate((raw["shake","effort"],raw["shake","force"]),axis=2)
    j=recover(np.concatenate([a,b],2),train)
    u=recover(a,train)[:,:,0]
    v=recover(b,train)[:,:,0]
    for bits in (2,4,8,16):
        h=bits//2
        for label,p,q,k in (("one",j[:,:,0],j[:,:,1],bits),("two",j[:,:,0],j[:,:,1],h),
                             ("audio",u,v,bits),("mech",u,v,0),("balanced",u,v,h),
                             ("mean_mech",a.mean(2),v,h)):
            if bits>8 and k in (0,bits):
                continue
            yield bits,label,*packcode(p,q,train,k,bits-k)
        if bits==8:
            for k in (1,2,3,5,6,7):
                yield bits,f"a{k}_m{bits-k}",*packcode(u,v,train,k,bits-k)

def onefold(raw,train,idx):
    i,j=idx
    codes=list(encode(raw,train))
    for task in s.TASKS:
        y=s.scale(raw[task],train)
        templates=y[train].mean(1)
        actual=s.other(y[~train])
        truths=[]
        for t in range(5):
            d=s.dist(actual[:,t],templates)
            truths.append(d[i]-d[j])
        for bits,m,code,z in codes:
            result=s.readout(z,train,y,.1,False)
            for t in range(5):
                dif=s.score_diff(result[:,t],templates,idx)
                stats=s.gstats(dif,truths[t])
                yield task,bits,m,t,code[~train,t],stats
            if m=="balanced" and bits==8:
                # Interchange a single coordinate between paired candidates.
                # Linear readout: subtract each coordinate's contribution
                # and insert the other candidate's contribution exactly.
                a=s.scale(z,train)
                fit=s.flat(a[train])
                target=s.flat(s.other(y[train]))
                coef=np.linalg.solve(fit.T@fit+.1*len(fit)*np.eye(2),fit.T@(target-target.mean(0)))
                for t in range(5):
                    r=result[:,t,:-1]
                    mem=a[~train,t]
                    for k,med in enumerate(("swap_audio","swap_mech")):
                        delta=(mem[j,k]-mem[i,k])[:,None]*coef[k]
                        d=s.dist(r[i]+delta,templates)-s.dist(r[j]-delta,templates)
                        yield task,bits,med,t,code[~train,t],s.gstats(d,truths[t])

def run(cache,dest):
    records=[]
    snapshots=[]
    for r in s.HASHES:
        obj,col,c,w,raw=s.load(cache,r)
        for split,groups in [("combo",(c+w)%3),("color",col)]:
            for fold in np.unique(groups):
                train=groups!=fold
                i,j=np.nonzero(np.triu(col[~train,None]==col[~train][None,:],1))
                ii,jj=np.flatnonzero(~train)[np.array([i,j])]
                for task,bits,m,t,code,stats in onefold(raw,train,(i,j)):
                    if split=="color" and (bits!=8 or m not in ("one","two","balanced","mech","audio")):
                        continue
                    if split=="combo" and task==s.TASKS[0] and bits==8 and m=="balanced":
                        snapshots.extend((r,fold,obj[q],t,num,num//16,num%16) for q,num in zip(np.flatnonzero(~train),code))
                    for left,right,v in zip(ii,jj,stats):
                        records.append((r,split,fold,"-".join(task),bits,m,t,obj[left],obj[right],
                                        int(w[left]==w[right]),*v))
            print(r,split,flush=True)
    s.table(dest/"codes.csv","robot fold object trial byte audio_bin mechanical_bin",snapshots)
    s.table(dest/"budget_pairs.csv","robot split fold task bits scheme trial left right same_weight accuracy regret random_regret ties minority",records)
    group=defaultdict(list)
    for r,split,fold,task,bits,m,t,left,right,equal,*stats in records:
        group[r,split,task,bits,m].append((t,equal,*stats))
    rows=[]
    for key,vals in group.items():
        x=np.array(vals)
        for mask,name in ((np.ones(len(x),bool),"all"),(x[:,1]==1,"equal"),(x[:,1]==0,"different")):
            main=s.metrics(x[mask,2:])
            trial=[s.metrics(x[mask&(x[:,0]==t),2:])[3] for t in range(5)]
            rows.append((*key,name,*main,*trial))
    s.table(dest/"budget.csv","robot split task bits scheme subset accuracy_pct regret random_regret saved_pct ties_pct minority_pct trial0 trial1 trial2 trial3 trial4",rows)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,default=Path("."))
    ap.add_argument("--out",type=Path,default=Path("results"))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.cache,args.out)
