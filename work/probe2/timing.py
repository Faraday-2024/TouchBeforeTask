"""Nested selection of task-specific versus shared bit allocation.
A candidate pair is never used to pick the bit allocation applied to it.
"""
import study as s
import budget
import argparse, itertools
from collections import defaultdict
from pathlib import Path
import numpy as np

def predict_grid(raw,col,train,full=False):
    i,j=np.nonzero(np.triu(col[~train,None]==col[~train][None,:],1))
    a=raw["shake","audio"]
    b=np.concatenate((raw["shake","effort"],raw["shake","force"]),axis=2)
    u=budget.recover(a,train)[:,:,0]
    v=budget.recover(b,train)[:,:,0]
    grid={}
    conflict={}
    for cap in (2,4,8):
        for k in range(cap+1):
            _,z=budget.packcode(u,v,train,k,cap-k)
            perf=[]
            for task in s.TASKS:
                y=s.scale(raw[task],train)
                templates=y[train].mean(1)
                ref=s.other(y[~train])
                response=s.readout(z,train,y,.1,False)
                ts=[]
                for t in range(5):
                    losses=s.dist(ref[:,t],templates)
                    delta=losses[i]-losses[j]
                    d=s.score_diff(response[:,t],templates,(i,j))
                    ts.append(s.gstats(d,delta))
                    if full and cap==8 and k==4:
                        conflict[task,t]=(delta,d)
                perf.append(np.stack(ts))
            grid[cap,k]=np.stack(perf)
    return grid,conflict

def quality(x):
    # [task,trial,pair,metric] -> first average over pairs and trials,
    # then normalize independently within each of the two tasks.
    return 100*(1-x[:,:,:,1].sum((1,2))/x[:,:,:,2].sum((1,2)))

def run(cache,out):
    selection=[]
    final=defaultdict(list)
    conflict_rows=[]
    examples=[]
    for robot in s.HASHES:
        obj,col,c,w,raw=s.load(cache,robot)
        for fold in range(3):
            train=(c+w)%3!=fold
            # Nested validation: leave one color out from the 60 training objects.
            inner_col=col[train]
            inner_raw={key:x[train] for key,x in raw.items()}
            vals=defaultdict(list)
            for color in np.unique(inner_col):
                grid,_=predict_grid(inner_raw,inner_col,inner_col!=color)
                for key,x in grid.items():
                    vals[key].append(x)
            # Freeze allocations before scoring the outer test objects.
            plans={}
            for cap in (2,4,8):
                counts=sorted(range(cap+1),key=lambda k:(abs(k-cap/2),k))
                evidence=np.stack([quality(np.concatenate(vals[cap,k],axis=2)) for k in counts])
                fixed=counts[evidence.mean(1).argmax()]
                informed=[counts[n] for n in evidence.argmax(0)]
                plans[cap]={"early":informed, "late":[fixed]*2,"half":[cap//2]*2}
                for k,e in zip(counts,evidence):
                    selection.append((robot,fold,cap,k,*e,int(k==fixed),int(informed[0]==k),int(informed[1]==k)))
            grid,records=predict_grid(raw,col,train,True)
            for cap,plan in plans.items():
                for method,allocation in plan.items():
                    for ti,task in enumerate(s.TASKS):
                        f=grid[cap,allocation[ti]][ti]
                        final[robot,cap,method,"-".join(task)].append((allocation[ti],f))
            ii,jj=np.nonzero(np.triu(col[~train,None]==col[~train][None,:],1))
            left,right=np.flatnonzero(~train)[np.array([ii,jj])]
            # Same candidate pair and reference container. Evaluate opposition
            # of two target actions conditional on their measured preferences.
            winners=[]
            for t in range(5):
                x,dx=records[s.TASKS[0],t]
                y,dy=records[s.TASKS[1],t]
                mask=x*y<0
                win=(1+np.sign(x*dx))*(1+np.sign(y*dy))*.25
                opp=dx*dy<0
                proper=((x*dx>0)&(y*dy>0)&mask)
                winners.append((proper,x,y,dx,dy))
                for which,cut in [("all",left>=0),("equal",w[left]==w[right])]:
                    use=mask&cut[:,None]
                    conflict_rows.append((robot,fold,t,which,cut.sum()*x.shape[1],int(use.sum()),
                        win[use].sum(),int(opp[use].sum()),int((opp&cut[:,None]).sum())))
            stable=np.logical_and.reduce([z[0] for z in winners])
            x0=winners[0][1]
            for _,x,y,dx,dy in winners:
                stable&=x*x0>0
            for k,q in zip(*np.nonzero(stable)):
                examples.append((robot,fold,obj[left[k]],obj[right[k]],obj[train][q],
                                int(w[left[k]]==w[right[k]]),*[z[k,q] for z in winners[0][1:]]))
            print(robot,fold,"done",flush=True)
    rows=[]
    for (r,cap,m,task),blocks in final.items():
        x=np.concatenate([a for k,a in blocks],axis=1)
        rows.append((r,cap,m,task,*(k for k,a in blocks),*s.metrics(x.reshape(-1,5)),
                     *[s.metrics(part)[3] for part in x]))
    s.table(out/"timing.csv","robot bits policy task audio_bits_fold0 audio_bits_fold1 audio_bits_fold2 accuracy_pct regret random_regret saved_pct ties_pct minority_pct trial0 trial1 trial2 trial3 trial4",rows)
    s.table(out/"inner.csv","robot fold bits audio_bits hold_pct drop_pct late_selected early_hold early_drop",selection)
    s.table(out/"conflicts.csv","robot fold trial subset n_queries conflicts both_correct predicted_switch_on_conflict predicted_switch",conflict_rows)
    s.table(out/"examples.csv","robot fold left right reference equal_weight actual_hold_delta actual_drop_delta predicted_hold_delta predicted_drop_delta",examples)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,default=Path("."))
    ap.add_argument("--out",type=Path,default=Path("results"))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.cache,args.out)
