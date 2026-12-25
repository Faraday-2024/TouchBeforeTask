"""Executable consistency checks and source records for the paired illustration."""
import study as s
import budget, csv, json, argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

def rows(p):
    with p.open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)

def main(cache,out):
    audit={}
    cols=["robot","task","memory"]
    main_scores={tuple(r[k] for k in cols):r for r in rows(out/"scores.csv")
                 if r["split"]=="combo" and r["reg"]=="0.1" and r["trial"]=="0" and r["reader"]=="linear"}
    check=defaultdict(lambda:[0.,0.,0.,0])
    for r in rows(out/"queries.csv"):
        key=tuple(r[k] for k in cols)
        dl=float(r["predicted_delta"])
        truth=float(r["observed_delta"])
        correct=.5 if dl==0 or truth==0 else int(dl*truth>0)
        a=check[key]
        a[0]+=correct
        a[1]+=(1-correct)*abs(truth)
        a[2]+=abs(truth)/2
        a[3]+=1
    assert len(check)==16
    for key,(acc,reg,coin,n) in check.items():
        assert n==13500
        assert abs(100*acc/n-float(main_scores[key]["accuracy_pct"]))<1e-6
        assert abs(100*(1-reg/coin)-float(main_scores[key]["saved_pct"]))<1e-6
    audit["checked_signed_queries"]=sum(v[3] for v in check.values())
    for r in rows(out/"audit.csv"):
        if r["subset"]=="all" and r["task"] in ("hold-force","drop-audio") and r["memory"] in ("repeat7","full"):
            assert abs(float(r["trial0"])-float(main_scores[tuple(r[k] for k in cols)]["saved_pct"]))<1e-6
    locked={(r["robot"],r["task"],r["bits"]):float(r["saved_pct"]) for r in rows(out/"budget.csv")
            if r["scheme"]=="balanced" and r["subset"]=="all" and r["split"]=="combo"}
    for r in rows(out/"timing.csv"):
        if r["policy"]=="half":
            assert np.isclose(locked[r["robot"],r["task"],r["bits"]],float(r["saved_pct"]))
    codes={(r["robot"],r["object"],int(r["trial"])):int(r["byte"]) for r in rows(out/"codes.csv")}
    assert len(codes)==900
    examples=[]
    left="blue-dices-150g"
    right="blue-pasta-150g"
    for robot in s.HASHES:
        obj,col,c,w,raw=s.load(cache,robot)
        for fold in range(3):
            tr=(c+w)%3!=fold
            assert tr.sum()==60
            data=dict(s.encoders(raw,tr,c,w,.1,True))
            # Mutating all non-shake outcomes on the outer test set must
            # not change a byte of the two main banks or any predictions.
            altered={k:v.copy() for k,v in raw.items()}
            for k in altered:
                if k[0]!="shake":
                    altered[k][~tr]=99999.
            changed=dict(s.encoders(altered,tr,c,w,.1,True))
            for name in data:
                assert np.array_equal(data[name],changed[name])
                for task in s.TASKS:
                    p=s.readout(data[name],tr,s.scale(raw[task],tr),.1,False)
                    pp=s.readout(changed[name],tr,s.scale(altered[task],tr),.1,False)
                    assert np.array_equal(p,pp)
            q,z=next((q,z) for bits,m,q,z in budget.encode(raw,tr) if bits==8 and m=="balanced")
            for i in np.where(~tr)[0]:
                for k in range(5):
                    assert q[i,k]==codes[robot,obj[i],k]
            if fold!=0:
                continue
            ii=[list(obj[~tr]).index(id_) for id_ in (left,right)]
            for task in s.TASKS:
                y=s.scale(raw[task],tr)
                # Recompute ridge via augmented least squares instead of normal equations.
                zn=s.scale(z,tr)
                fit=s.flat(zn[tr])
                mean=y[tr].mean(axis=(0,1))
                yy=s.flat(s.other(y[tr]))-mean
                coef=np.linalg.lstsq(np.vstack([fit,np.sqrt(.1*len(fit))*np.eye(2)]),
                    np.vstack([yy,np.zeros((2,yy.shape[1]))]),rcond=None)[0]
                preds=zn[~tr]@coef+mean
                assert np.allclose(preds,s.readout(z,tr,y,.1,False)[:,:,:-1])
                for ref in np.where(tr&(col=="blue"))[0]:
                    target=y[ref].mean(0)
                    for k in range(5):
                        observed=y[~tr][ii][:,np.arange(5)!=k,:].mean(1)
                        a=((preds[ii,k]-target)**2).mean(1)
                        b=((observed-target)**2).mean(1)
                        examples.append((robot,left,right,obj[ref],k,"-".join(task),
                                         codes[robot,left,k],codes[robot,right,k],*a,*b))
    audit["nonshake_test_mutation"]="unchanged memories and predictions"
    audit["verified_codes"]=len(codes)
    audit["direct_distance_examples"]=len(examples)
    audit["numpy"]=np.__version__
    s.table(out/"case_values.csv","robot left right reference trial task byte_left byte_right pred_left pred_right actual_left actual_right",examples)
    (out/"checks.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(audit)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,default=Path("."))
    ap.add_argument("--out",type=Path,default=Path("results"))
    args=ap.parse_args()
    main(args.cache,args.out)
