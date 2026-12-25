"""Paid post-choice audits with selected-only feedback, no change-point information to learner."""
import numpy as np
from active import *
from verify import revise,permute_slide

BLOCK=64
LENGTH=48
def stream(tr,te,scale):
    model=Model(tr,scale,1)
    pl=Planner(model,.5)
    out=[]
    for rep in range(32):
        obs,ids=episodes(te,BLOCK*LENGTH,62000+rep)
        clean=pack(obs,model.bounds,1).reshape(-1,2,3)
        broken=clean.copy()
        for j in range(2):
            broken[:,j]=permute_slide(clean[:,j],63000+rep*2+j)
        y=outcome(te,ids,scale,.5)
        rng=np.random.default_rng(64000+rep)
        tie=rng.integers(0,2,len(clean))
        coin=rng.random(len(clean))
        audit_kind=rng.integers(0,2,len(clean))
        for scenario in ('shift','stable'):
            for method,audit in [('frozen',0.),('selected',0.),('audit02',.02),('audit10',.10),('informed',0.)]:
                hist=[]
                r=np.ones(2)
                for block in range(LENGTH):
                    phase=block//16
                    fault=(scenario=='shift' and phase==1)
                    sl=slice(block*BLOCK,(block+1)*BLOCK)
                    x=broken[sl] if fault else clean[sl]
                    if method=='informed':
                        r=np.array([float(not fault),1.])
                    before=r.copy()
                    policy=revise(pl,r)
                    decisions=policy.solve(PRICE)[0]
                    act,ch=play(policy,x,decisions)
                    choice=np.where(ch==.5,tie[sl],ch).astype(int)
                    a=act[:,0]-1
                    bought=(a>=0)&(a//2==choice)
                    pay=(coin[sl]<audit)&~(bought&(audit_kind[sl]==a%2))
                    # Only one outcome is revealed. Additional reads cannot revise the decision.
                    row=np.arange(BLOCK)
                    selected=y[sl][row,choice]
                    code=x[row,choice,0]
                    statistics=np.zeros((2,2))
                    for k in range(2):
                        ix=np.flatnonzero((bought&(a%2==k))|(pay&(audit_kind[sl]==k)))
                        read=x[ix,choice[ix],k+1]
                        old=pl.mean[0][code[ix]]
                        d=pl.mean[1<<k][code[ix]*B+read]-old
                        statistics[k]=[d@(selected[ix]-old),d@d]
                    hist.append(statistics)
                    if method not in ('informed','frozen'):
                        cross,square=np.sum(hist[-4:],axis=0).T
                        # Two units of prior squared predictive innovation, centered at previous r.
                        r=np.clip((cross+2*r)/(square+2),0.,1.)
                    # The evaluator alone receives the better counterfactual outcome.
                    loss=selected-y[sl].min(1)
                    total=loss+PRICE*((a>=0).astype(int)+pay.astype(int))
                    out.append(dict(rep=rep,scenario=scenario,method=method,block=block,phase=phase,
                           r_slide=before[0],r_press=before[1],regret=loss.mean(),total=total.mean(),
                           slide=np.isin(a,[0,2]).mean(),press=np.isin(a,[1,3]).mean(),audit=pay.mean()))
        if rep%8==7:
            print(rep+1,'streams')
    save('stream_blocks.csv',out)
    summary=[]
    for sc in ('shift','stable'):
        for name in ('frozen','selected','audit02','audit10','informed'):
            sub=[q for q in out if q['scenario']==sc and q['method']==name]
            item=dict(scenario=sc,method=name)
            for k in ['total','regret','audit']:
                item[k]=np.mean([q[k] for q in sub])
            for phase in range(3):
                part=[q for q in sub if q['phase']==phase]
                for k in ['total','r_slide','slide','press']:
                    item[k+str(phase)]=np.mean([q[k] for q in part])
            summary.append(item)
            print(sc,name,*[round(item[k],5) for k in ['total','total0','total1','total2','audit']])
    save('stream.csv',summary)
if __name__=='__main__':
    tr,va,te,scale=bank()
    stream(tr,te,scale)
