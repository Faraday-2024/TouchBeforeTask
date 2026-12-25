"""Paired estimates. No unacquired feedback enters fitted models."""
from experiment13 import *
def weights(n,seed,reps=20000):
    rng=np.random.default_rng(seed)
    x=np.empty((reps,n))
    for start in range(0,reps,250):
        ids=rng.integers(n,size=(250,n))
        x[start:start+250]=np.bincount((ids+n*np.arange(250)[:,None]).ravel(),minlength=250*n).reshape(250,n)/n
    return x
def info(delta,w):
    bounds=np.quantile(w@delta,[.025,.975])
    t=int(.05*len(delta))
    return dict(diff=delta.mean(),lo=bounds[0],hi=bounds[1],trim=np.sort(delta)[t:len(delta)-t].mean(),
        wins=(delta>1.e-11).sum(),ties=(np.abs(delta)<=1.e-11).sum())
def summarize(data,n,groups,checks,seed):
    fields=list(data[0])[8:]
    w=weights(n,seed)
    store={}
    for z in data:
        key=(z['case'],z['policy'],int(z['stage']))
        if key not in store:store[key]=np.full((n,len(fields)),np.nan)
        j=int(z['rep'])
        assert np.isnan(store[key][j,0])
        store[key][j]=[float(z[k]) for k in fields]
    assert all(np.isfinite(a).all() for a in store.values())
    summary=[];paired=[]
    for name,cases in groups.items():
        cells={}
        def get(pol,t):
            if (pol,t) not in cells:
                x=np.mean([store[c,pol,t] for c in cases],0)
                d=dict(zip(fields,x.mean(0)))
                if name not in ['main','small','big']+MAIN:
                    for key in ('condition','cue','exact','route','pair','certain'):d[key]=''
                if pol=='sparse':
                    for key in ('alert','final','peak','cred','certain','predsum','nscore'):d[key]=''
                if pol=='old':
                    for key in ('condition','cue','exact','route','pair','certain','cred','qualified'):d[key]=''
                summary.append(dict(group=name,policy=pol,stage=t,n=n*len(cases),**d))
                cells[pol,t]=x
            return cells[pol,t]
        for p,t,b,u,cols in checks:
            a0=get(p,t);a1=get(b,u)
            for k in cols:
                if k in ('exact','cue','condition','route','pair','certain') and name not in ['main','small','big']+MAIN:continue
                j=fields.index(k)
                sign=1 if k in ('exact','cue','condition','route','pair','certain','qualified') else -1
                paired.append(dict(group=name,policy=p,stage=t,ref=b,at=u,metric=k,**info(sign*(a0[:,j]-a1[:,j]),w)))
    return summary,paired
MIX={'main':MAIN,'small':MAIN[::2],'big':MAIN[1::2],**{c:[c] for c in CASES}}
def main(verify):
    data=rows('records')
    assert len(data)==128*len(CASES)*33
    checks=[]
    for t in CHECKS[1:]:
        for p in RULES[1:]+['sparse']:
            checks.append(('active',t,p,t,['mse','regret','loss','cue','exact']))
    for p in RULES[1:]:
        checks.append(('active_stop',-1,p+'_stop',-1,['mse','loss','short','spent','exact','regret']))
    for p,t in [('old',0),('pilot',0)]+[(p,t) for p in ('cycle','focus','active','sparse') for t in CHECKS[1:]]:
        checks.append(('active_stop',-1,p,t,['loss','short','regret','mse']))
    a,b=summarize(data,128,MIX,checks,1422001)
    table('summary',a,verify);table('paired',b,verify)
if __name__=='__main__':once('analysis',main)

