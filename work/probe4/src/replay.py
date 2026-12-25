"""Robot-record replay. Python 3.12, NumPy 2.x. See docs/replay.md."""
import sys
from pathlib import Path
import numpy as np
from active import save,PRICE
from records import load,scale,MODES,TASKS

def nearest(x,c):
    return ((x*x).sum(1)[:,None]+(c*c).sum(1)-2*x@c.T)

def cluster(x,train,b,seed):
    a=x[train].reshape(300,-1)
    rng=np.random.default_rng(seed)
    best=np.inf
    for _ in range(6):
        c=a[rng.choice(len(a),size=b,replace=False)]
        for j in range(60):
            labels=nearest(a,c).argmin(1)
            u=np.stack([a[labels==t].mean(0) if np.any(labels==t) else c[t] for t in range(b)])
            if np.array_equal(c,u):
                break
            c=u
        err=nearest(a,c).min(1).sum()
        if err<best:
            centroids=c.copy()
            best=err
    return nearest(x.reshape(450,-1),centroids).argmin(1).reshape(90,5)

def code(x,train):
    a=x[train].reshape(300,-1)
    _,v=np.linalg.eigh(a.T@a)
    q=x@v[:,[-1,-2]]
    m=q>np.median(q[train],axis=(0,1))
    return 2*m[:,:,0].astype(int)+m[:,:,1]

def target(t,train,offset):
    anchor=t[train].mean(1)
    future=(t.sum(1,keepdims=True)-t-np.roll(t,-offset,axis=1))/3
    q=((future*future).sum(2,keepdims=True)+(anchor*anchor).sum(1)-2*future@anchor.T)/t.shape[-1]
    a=q[train]
    den=np.abs(a[:,None]-a[None,:]).mean()/2
    return q/den

def table(m,s,y,b):
    y=y.reshape(300,-1)
    groups=np.eye(4)[m.ravel()]
    n=groups.sum(0)
    base=(groups.T@y)/np.maximum(n[:,None],1)
    base[n==0]=y.mean(0)
    c=np.eye(4*b)[m.ravel()*b+s.ravel()]
    count=c.sum(0).reshape(4,b)+2
    after=((c.T@y).reshape(4,b,-1)+2*base[:,None,:])/count[:,:,None]
    prob=count/count.sum(1,keepdims=True)
    assert np.allclose((prob[:,:,None]*after).sum(1),base)
    return base,prob,after

def score(m,sensors,train,y,b,idx,info):
    params=[table(m[train],s[train],y[train],b) for s in sensors]
    l,r=idx
    ml=m[l].ravel()
    mr=m[r].ravel()
    base=params[0][0]
    l0,r0=base[ml],base[mr]
    old=np.minimum(l0,r0)
    options=[np.zeros_like(old)]
    for i,(_,prob,after) in enumerate(params):
        for u,other in [(ml,r0),(mr,l0)]:
            expected=(prob[u,:,None]*np.minimum(after[u],other[:,None,:])).sum(1)
            options.append(old-expected-PRICE)
    values=np.stack(options)
    # Only the chosen sensor for a chosen object contributes to its final prediction.
    truth_l=y[l].reshape(-1,60)
    truth_r=y[r].reshape(-1,60)
    results=[]
    for name,allow in [('none',[0]),('pick',[0,1,2]),('push',[0,3,4]),('repeat',[0,5,6]),
                       ('active',list(range(7))),('active_no_repeat',list(range(5)))]:
        selected=np.asarray(allow)[np.argmax(values[allow],axis=0)]
        left,right=l0.copy(),r0.copy()
        for key in allow[1:]:
            i=(key-1)//2
            a,t=np.where(selected==key)
            if key%2:
                left[a,t]=params[i][2][ml[a],sensors[i][l].ravel()[a],t]
            else:
                right[a,t]=params[i][2][mr[a],sensors[i][r].ravel()[a],t]
        choice=np.where(abs(left-right)<1e-10,.5,(left>right).astype(float))
        regret=(1-choice)*truth_l+choice*truth_r-np.minimum(truth_l,truth_r)
        fee=PRICE*(selected>0)
        results.append(dict(**info,method=name,queries=fee.size,regret=regret.mean(),fee=fee.mean(),
                      total=(regret+fee).mean(),n=(selected>0).mean(),
                      pick=np.isin(selected,[1,2]).mean(),push=np.isin(selected,[3,4]).mean(),
                      repeat=np.isin(selected,[5,6]).mean(),random=np.abs(truth_l-truth_r).mean()/2))
    return results

def run(cache):
    rows=[]
    for robot in ['Baxter','UR5']:
        obj,color,c,w,raw=load(cache,robot)
        for g in range(3):
            tr=(c+w)%3!=g
            assert not set(zip(c[tr],w[tr]))&set(zip(c[~tr],w[~tr]))
            ii,jj=np.triu_indices(len(obj),1)
            ok=(~tr[ii])&(~tr[jj])&(color[ii]==color[jj])
            idx=ii[ok],jj[ok]
            assert len(idx[0])==75
            signals=[np.concatenate([scale(raw[action,mode],tr) for mode in MODES],axis=-1)
                       for action in ('pick','push','shake')]
            m=code(signals[2],tr)
            for b in (4,8):
                measured=[cluster(v,tr,b,129+b*10+i) for i,v in enumerate(signals)]
                for off in (1,2):
                    s=[np.roll(v,-off,axis=1) for v in measured]
                    for task in TASKS:
                        y=target(scale(raw[task],tr),tr,off)
                        info=dict(robot=robot,fold=g,bins=b,offset=off,task=task[0])
                        rows+=score(m,s,tr,y,b,idx,info)
    summary=[]
    keys=['robot','bins','offset','task','method']
    for key in sorted({tuple(z[k] for k in keys) for z in rows}):
        r=[z for z in rows if tuple(z[k] for k in keys)==key]
        assert len(r)==3 and sum(z['queries'] for z in r)==67500
        summary.append(dict(zip(keys,key))|{k:np.mean([z[k] for z in r]) for k in list(r[0])[7:]})
    save('robot_folds.csv',rows)
    save('robot_summary.csv',summary)
    print(len(rows),'robot fold rows verified')

if __name__=='__main__':
    run(Path(sys.argv[1] if len(sys.argv)>1 else 'cache'))
