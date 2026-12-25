"""Locked 08F replication of the 08E eight-segment predictor. No tuning or task labels."""
from shared import *
def ridge(x,y,s,q):
    u=x[s];mu=u.mean(0);scale=np.maximum(u.std(0),1e-8)
    A=(u-mu)/scale;B=(x[q]-mu)/scale
    m=y[s].mean(0)
    return m+B@np.linalg.solve(A.T@A+np.eye(A.shape[1]),A.T@(y[s]-m))
def predict(x,delta,s,q):
    p=ridge(x,delta,s,q)
    z=np.stack([ridge(np.delete(x,i,axis=1),x[:,i],s,q)for i in range(8)],1)
    z-=z.mean(1,keepdims=True)
    u=x[q]-x[q].mean(1,keepdims=True)
    d=(z*z).sum(1)
    w=np.clip(np.divide((u*z).sum(1),d,out=np.zeros_like(d),where=d>1.e-15),0.,1.)
    return p,w,z
def run():
    w,suction=data()
    rows=[];summary=[];criteria=[];details=[]
    for sensor,series in [('wrench',np.linalg.norm(w[:,:,:3],axis=2)),('suction',suction)]:
        means=series.reshape(480,16,8).mean(2)
        x=means[:,:8];delta=means[:,8:]-x.mean(1,keepdims=True)
        for g,s,q in splits():
            p,weight,z=predict(x,delta,s,q)
            truth=delta[q];prior=delta[s].mean(0)
            err=lambda val:np.square(val-truth).mean(-1)
            loss=dict(carry=err(0),prior=err(prior),ridge=err(p),check=err(weight[:,None]*p),
                      shuffle=err(p[None,:,:]*weight[:,None,None]).mean(0))
            mse={k:v.mean() for k,v in loss.items()}
            ratio={k+'_r':v/mse['carry'] if mse['carry']>0 else float('nan')for k,v in mse.items()}
            rows.append(dict(sensor=sensor,**g,**mse,**ratio,weight=weight.mean(),zero=int(mse['carry']==0),
                             zeros=int(sum(weight==0)),ones=int(sum(weight==1))))
            for j,ix in enumerate(q):
                details.append(dict(sensor=sensor,**g,row=ix,weight=weight[j],**{k:v[j]for k,v in loss.items()}))
        for case in ['same','new']:
            h=[r for r in rows if r['sensor']==sensor and r['case']==case]
            assert len(h)==(20 if case=='same'else 60)
            avg=lambda h,k:np.mean([r[k]for r in h])
            for name in ['prior','ridge','check','shuffle']:
                win=lambda ctrl:sum(r[name]<r[ctrl]for r in h)
                summary.append(dict(sensor=sensor,case=case,method=name,blocks=len(h),zero=sum(r['zero']for r in h),
                    ratio=avg(h,name+'_r'),pooled=avg(h,name)/avg(h,'carry')if avg(h,'carry')>0 else np.nan,
                    mse=avg(h,name),base=avg(h,'carry'),vs_carry=win('carry'),vs_ridge=win('ridge'),weight=avg(h,'weight')))
            bysurf=[[r for r in h if r['surface']==c]for c in sorted(set(r['surface']for r in h))]
            wins=lambda ctrl:sum(r['check']<r[ctrl]for r in h)
            surfwin=lambda ctrl,suffix:sum(avg(group,'check'+suffix)<avg(group,ctrl+suffix)for group in bysurf)
            valid=not any(r['zero']for r in h)
            risk=(wins('ridge')>=45 and surfwin('ridge','_r')==5)
            transfer=(avg(h,'check_r')<1 and avg(h,'check')<avg(h,'carry') and surfwin('carry','_r')>=4)
            preserve=(wins('carry')>=15 and avg(h,'check')<avg(h,'carry'))
            criteria.append(dict(sensor=sensor,case=case,n=len(h),valid=int(valid),vs_ridge=wins('ridge'),vs_carry=wins('carry'),
                   surface_ridge_r=surfwin('ridge','_r'),surface_ridge_mse=surfwin('ridge',''),
                   surface_carry_r=surfwin('carry','_r'),surface_carry_mse=surfwin('carry',''),
                   risk=int(valid and risk)if case=='new'else '-',positive=int(valid and risk and transfer)if case=='new'else '-',
                   kept=int(valid and preserve)if case=='same'else '-'))
    save('results/main.csv',rows)
    save('results/episodes.csv',details)
    save('results/summary.csv',summary)
    save('results/criteria.csv',criteria)
    surf=aggregate(rows,['sensor','surface','case'],['carry','ridge','check','ridge_r','check_r','weight','shuffle_r'])
    save('results/surfaces.csv',surf)
    for r in summary:print(r['sensor'],r['case'],r['method'],*[round(r[k],5)for k in ['ratio','pooled','vs_carry','vs_ridge','weight']])
    for r in criteria:print(r)
if __name__=='__main__':run()
