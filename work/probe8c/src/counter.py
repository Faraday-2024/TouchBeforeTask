"""Post-plan analysis: preserve the per-trial count when switching receiver or action."""
from shared import *
def main():
    verify('results/locked.sha256')
    verify('results/held.sha256')
    locked=np.load('results/locked.npz')
    actions=np.load('results/branches.npz')
    demo=np.load('data/demo.npy');truth=np.load('data/held.npy')
    amp=directions()[1][S:]
    results=[];usage=[]
    for j,task in enumerate(['sweep','pulse']):
        groups={}
        for seed in [83,149,271]:
            k='future_'+str(seed)
            act=locked[k+'__full'][2,:,j].astype(int)
            val=losses(actions[k],truth,demo)[:,j]
            one=count[act]==1
            side=(act-1)%2
            alt=np.array([0,2,1,4,3,6,5,7])[act]
            alternatives={'chosen':act,'opposite':alt,'repeat':np.where(one,1+side,act),
                'match':np.where(one,3+side,act),'standard':np.where(one,5+side,act),
                'standardWeak':np.where(one,5+amp.argmin(1),act)}
            for name,a in alternatives.items():
                assert np.array_equal(count[a],count[act])
                groups.setdefault(name,[]).append(pulled(val,a)+.04*count[a])
            groups.setdefault('sameCountRandom',[]).append(np.where(one,val[:,1:7].mean(1),pulled(val,act))+.04*count[act])
            groups.setdefault('startStandard',[]).append(val[:,7])
            usage.append(dict(task=task,seed=seed,one=one.mean(),two=(act==7).mean(),stopped=(act==0).mean(),
                    countSingle=int(one.sum()),weakSingle=(side[one]==amp.argmin(1)[one]).mean()if one.any()else '',
                    repeats=((act==1)|(act==2)).mean(),copies=((act==3)|(act==4)).mean(),standards=((act==5)|(act==6)).mean()))
        m=np.random.default_rng(894010+j).multinomial(B,np.ones(B)/B,10000)/B
        for name,values in groups.items():
            a=np.mean(values,0)
            d=a-np.mean(groups['chosen'],0)
            lo,hi=np.quantile(m@d,[.025,.975])
            results.append(dict(task=task,alternative=name,total=a.mean(),extraLoss=d.mean(),low=lo,high=hi))
            print(task,name,*(round(t,5)for t in [a.mean(),d.mean(),lo,hi]))
    rows('diagnostics',results);rows('usage',usage)
if __name__=='__main__':main()
