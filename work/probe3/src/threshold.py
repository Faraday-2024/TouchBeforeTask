"""One-bit diagnostic. All task cutoffs and noisy policies are fit on training data only."""
from pathlib import Path
import numpy as np
from study import binary,data,sample,ranks,Scores,save

def denom(y):
    return np.asarray([np.abs(z[:,None]-z[None,:]).mean() for z in y.T])

def costs(y,kind,low,high):
    if kind=='shared':
        return y[:,[0,1]]
    if kind=='independent':
        return y[:,[0,2]]
    # Only actual slip displacement is used for both binary goals.
    slide=-y[:,0]
    return np.column_stack([slide<=low,slide>high]).astype(float)

def run(root):
    h,c,te,ct=data(root)
    obs,_=sample(h,16,100)
    o,_=sample(te,32,300)
    test=ranks(o,obs)
    train=ranks(obs,obs)
    rows=[]
    for f in ['shared','independent','same_cut','two_cuts']:
        for q in ([.5] if f!='two_cuts' else [.1,.2,.25,.3,.4]):
            a,b=np.quantile(-c[:,0],[q,1-q])
            y=costs(c,f,a,b)
            t=costs(ct,f,a,b)
            # Information bound, available only for analysis, never used to write the noisy code.
            late,early,direction=binary(t,np.ones(len(t))/len(t))
            z=(t-t.mean(0))/denom(t)/2
            agree=(z[:,0]*z[:,1])>0
            small=np.abs(z).min(1)
            formula=200*min(np.mean(small*agree),np.mean(small*(~agree)))
            assert abs(formula-(early-late))<1e-8
            # Calibrate conditional utility on each task's known physical cue.
            fitted=[]
            predicted=[]
            for j,col in enumerate([0,int(f=='independent')]):
                bins=np.minimum((train[:,col]*64).astype(int),63)
                key=np.minimum((test[:,col]*64).astype(int),63)
                avg=np.bincount(bins,weights=np.tile(y[:,j],16))/np.bincount(bins)
                assert np.isfinite(avg).all()
                fitted.append(avg[bins])
                predicted.append(avg[key])
            x=(np.column_stack(fitted)-y.mean(0))/denom(y)
            p=(np.column_stack(predicted)-y.mean(0))/denom(y)
            s=max([-1,1],key=lambda sign:np.abs(x[:,0]+sign*x[:,1]).mean())
            common=(p[:,0]+s*p[:,1]>=0).astype(int)
            shared=np.column_stack([common,s*common])
            separate=(p>=0).astype(int)
            def score(pred):
                sc=Scores(t)
                return np.array([sc.all(a)[:,0].mean() for a in pred.reshape(32,len(t),2)])
            u,v=score(separate),score(shared)
            rows.append(dict(condition=f,quantile=q,low_mm=a if 'cut' in f else '',
                             high_mm=b if 'cut' in f else '',early_bound=early,late_bound=late,
                             bound_gap=early-late,reverse=direction,sensor_early=u.mean(),
                             sensor_late=v.mean(),sensor_gap=(u-v).mean(),
                             q05=np.quantile(u-v,.05),q95=np.quantile(u-v,.95)))
    save(root/'threshold.csv',rows)
    for z in rows:
        print(z['condition'],z['quantile'],*[round(z[k],4) for k in ['early_bound','late_bound','bound_gap','sensor_early','sensor_late','sensor_gap']])

if __name__=='__main__':
    run(Path('results'))
