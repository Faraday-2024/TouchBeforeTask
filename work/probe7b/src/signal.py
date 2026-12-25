"""Post hoc: remove selection and varying query counts, examine score separation."""
from test_channels import *
import csv
def main():
    tr,_,te,scale=bank()
    m=Model6(tr,scale,q=2)
    w=World(te,m,scale,32,729553)
    # Only left pad, always measured. Apply a condition to every row by
    # collecting only the injected segment of each paired, simulated stream.
    rows=[]
    for case in ['rev_s','iid_s','rev_p','iid_p']:
        onset,k=setup(w,m,case)
        t=onset[None,:]+np.arange(768)[:,None]
        j=np.arange(w.n)
        c=w.obs[t,j,0,0]
        v=w.read[t,j,0,k]
        y=w.feedback[t,j,0]
        residual=y-m.avg[c]
        d=m.pred[k,c,v]-m.avg[c]
        vote=-np.sign(d)*np.sign(residual)
        for code in [-1,0,1,2,3]:
            mask=np.ones_like(c,bool) if code<0 else c==code
            rows.append(dict(case=case,code=code,n=mask.sum(),score=vote[mask].mean(),
                rms_pred=np.sqrt((d[mask]**2).mean()),
                effect=np.mean(d[mask]*residual[mask]),abstain=(d[mask]==0).mean()))
    root=Path('diagnostics')
    root.mkdir(exist_ok=True)
    with (root/'signal.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    for r in rows:
        print(r['case'],r['code'],r['n'],round(r['score'],3),round(r['effect'],3))
if __name__=='__main__':main()
