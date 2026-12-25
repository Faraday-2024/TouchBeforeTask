"""Introduce both downstream tasks after the final memory archive is closed."""
from common import *
import json,sys
def auc(x,y):
    return ((x[:,None]<y).mean()+.5*(x[:,None]==y).mean())
def evaluate(x,targ,tr,te,y,a,k):
    z=standardize(x,tr,a)
    q=te[a[te]==k]
    r=te[a[te]!=k]
    d=distance(z[q],z[r])
    same=(y[q,None]==y[r])
    good=d[same].reshape(len(q),30)
    bad=d[~same].reshape(len(q),30)
    hit=(good[:,:,None]<bad[:,None,:]).mean((1,2))+.5*(good[:,:,None]==bad[:,None,:]).mean((1,2))
    train=tr[a[tr]==k]
    X=z[train];T=targ[train];mu=T.mean()
    # Dual form of ridge least squares, intercept unpenalized.
    v=np.linalg.solve(X@X.T+np.eye(len(train)),T-mu)
    pred=mu+(z[q]@X.T)@v
    diff=pred-targ[q]
    return dict(acc=hit.mean(),mse=np.mean(diff**2),mae=np.mean(abs(diff)),var=T.var(),norm=np.mean(diff**2)/T.var())
def main():
    rows,y,a,c=meta()
    time=np.array([float(r['start'])for r in rows])
    dates=np.array([r['date'] for r in rows])
    targ=outcome()
    detail=[];diagnostics=[];folds=[]
    with np.load('results/memory.npz',allow_pickle=False)as mem:
        for f,s,t,tr,te in split(y,a,c):
            day='same' if len(set(dates[te[a[te]==1]]))==1 else 'split'
            common=dict(fold=f,left=s,right=t,day=day)
            for k in (0,1):
                l=time[(y==s)&(a==k)];r=time[(y==t)&(a==k)]
                q=auc(l,r)
                diagnostics.append(dict(**common,action=k,clock_separation=max(q,1-q),disjoint=int(l.max()<r.min() or r.max()<l.min()),mean_left=targ[(y==s)&(a==k)].mean(),mean_right=targ[(y==t)&(a==k)].mean()))
            for method in trained+simple:
                sub=[]
                for sd in (seeds if method in trained else [0]):
                    x=mem[f'{method}_{f}_{sd}']
                    assert x.shape[0]==300 and (method=='full'or x.shape[1]==8) and np.isfinite(x).all()
                    for k in (0,1):
                        metrics=evaluate(x,targ,tr,te,y,a,k)
                        row=dict(**common,method=method,seed=sd,action=k,**metrics)
                        detail.append(row);sub.append(row)
                agg={key:np.mean([r[key] for r in sub])for key in ['acc','norm','mae']}
                folds.append(dict(**common,method=method,**agg))
    savecsv('results/detail.csv',detail)
    savecsv('results/folds.csv',folds)
    savecsv('results/time_check.csv',diagnostics)
    stats=[]
    for day in ['same','split']:
        for method in trained+simple:
            h=[r for r in detail if r['day']==day and r['method']==method]
            def avg(key,k=None,sd=None):
                return np.mean([r[key]for r in h if (k is None or r['action']==k) and (sd is None or r['seed']==sd)])
            av={key:avg(key)for key in ['acc','norm','mae']}
            av.update({name:avg('acc',i)for i,name in enumerate(['vertical_to_rotation','rotation_to_vertical'])})
            for key in ['acc','norm']:
                values=[avg(key,sd=d)for d in set(r['seed']for r in h)]
                av.update({key+'_minseed':min(values),key+'_maxseed':max(values)})
            stats.append(dict(day=day,method=method,**av))
            print(day,method,*[round(float(v),5)for v in av.values()])
    savecsv('results/summary.csv',stats)
    tests=[]
    for metric,sign in [('acc',1),('norm',-1)]:
        def vals(k):
            return np.array([r[metric] for r in folds if r['method']==k and r['day']=='same'])
        for other in ['blank','shuffle','recon','pre','pca','pre_pca','total']:
            diff=sign*(vals('future')-vals(other))
            assert len(diff)==4
            rule='all' if other in ['blank','shuffle']else 'mean'
            ok=bool(np.min(diff)>0) if rule=='all'else bool(diff.mean()>0)
            tests.append(dict(metric=metric,other=other,rule=rule,delta=diff.mean(),min_delta=diff.min(),wins=int(sum(diff>0)),passed=int(ok)))
        print(metric,'pass',all(r['passed']for r in tests if r['metric']==metric))
    savecsv('results/gates.csv',tests)
    print('verdict based on',len(detail),'rows',len(folds),'fold-method means')
if __name__=='__main__':main()
