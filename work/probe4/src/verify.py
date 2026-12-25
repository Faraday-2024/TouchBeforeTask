"""Run from the project root with NumPy. No MuJoCo required."""
from active import *
import copy

def check():
    tr,va,te,scale=bank()
    mod=Model(tr,scale,1)
    pl=Planner(mod,.5)
    obs,ids=episodes(te,N*REPS,30100)
    x=pack(obs,mod.bounds,1).reshape(-1,2,3)
    y=outcome(te,ids,scale,.5)
    one,v=pl.solve(PRICE)
    two,v2=pl.solve(PRICE,2)
    pre,vp=pl.open_loop(PRICE)
    # Check every read request. Reverse every never-read result afterward.
    for depth,policy in [(1,one),(2,two)]:
        seen=np.zeros_like(x,dtype=bool)
        def record(ix,a):
            j,k=a//2,1+a%2
            assert not seen[ix,j,k].any()
            seen[ix,j,k]=True
            return x[ix,j,k]
        act,ch=execute(pl,x[:,:,0],record,policy,depth=depth)
        assert (seen.sum((1,2))==(act>0).sum(1)).all()
        z=x.copy()
        seen[:,:,0]=True
        z[~seen]=B-1-z[~seen]
        new,new_ch=play(pl,z,policy,depth=depth)
        assert np.array_equal(new,act) and np.array_equal(new_ch,ch)
        # Independent loss computation by explicit random tie convention.
        selected=np.where(ch==.5,y.mean(1),np.where(ch==0,y[:,0],y[:,1]))
        total=(selected-y.min(1)+PRICE*(act!=0).sum(1)).mean()
        table=list(csv.DictReader((ROOT/'summary.csv').open()))
        target=next(t for t in table if int(t['fmt'])==1 and float(t['w'])==.5 and
                float(t['cost'])==PRICE and t['method']==('one' if depth==1 else 'two'))
        assert abs(float(target['total'])-total)<1.e-9
        print('replay',depth,'decisions',len(act),'observations',np.count_nonzero(act),'verified',total)
    # Closed form check by posterior movement beyond the other candidate.
    g=pl.values()
    err=[]
    for i,j in np.ndindex(K,K):
        for a in range(4):
            left,right=(i,j) if a<2 else (j,i)
            old=pl.mean[0][left]
            other=pl.mean[0][right]
            new=pl.mean[1<<(a%2)]
            delta=(new-other) if old<=other else (other-new)
            gain=mod.trans[0,a%2][left]@np.maximum(0,delta)
            err.append(abs(gain-g[a,i,j]))
    assert max(err)<1.e-9
    empirical,cnt=response(pl,x,y)
    gaps=np.abs(g-empirical)
    print('crossing formula max error',max(err),'value MAE',np.average(gaps.mean(0),weights=cnt))
    # What does the second step depend upon?
    branch=[]
    for i,j in np.ndindex(K,K):
        a=two[0][i,j]-1
        if a<0:
            continue
        h=1<<a
        for r in range(B):
            l,q=(i*B+r,j) if a<2 else (i,j*B+r)
            pr=mod.trans[0,a%2][i if a<2 else j,l if a<2 else q]
            if pr==0:
                continue
            branch.append(dict(left=i,right=j,first=LABELS[a+1],read_bin=r,probability=pr,
                next=LABELS[two[h][l,q]],immediate_pick_right=pl.pick[h][l,q],
                further_net_gain=pl.stop[h][l,q]-v2[h][l,q]))
    save("branches.csv",branch)
    # Equal stop gate, different choice of sensor. Maximal expected variance reduction.
    var=[]
    for a in range(4):
        avg=pl.mean[0]
        t=pl.mean[1<<(a%2)]
        shrink=mod.trans[0,a%2]@(t*t)-avg**2
        var.append(np.broadcast_to(shrink[:,None] if a<2 else shrink[None,:],(K,K)))
    var=np.stack(var)
    most=np.argmax(var,axis=0)+1
    cv,ci=episodes(va,32768,25000)
    cx=pack(cv,mod.bounds,1).reshape(-1,2,3)
    val,ct=response(pl,cx,outcome(va,ci,scale,.5))
    best=np.take_along_axis(val,(most-1)[None],axis=0)[0]
    def choose(score):
        # Cross-validate a single threshold (including the option to never probe).
        cut=np.r_[-np.inf,np.unique(score)]
        obj=[np.sum(ct*(best-PRICE)*(score>k)) for k in cut]
        return np.where(score>cut[np.argmax(obj)],most,0)
    margin=-np.abs(pl.mean[0][:,None]-pl.mean[0][None,:])
    variants={'max_variance_same_gate':np.where(one[0]>0,most,0),
              'max_variance_fit_gate':choose(var.max(0)),
              'small_margin_fit_gate':choose(margin),'expected_value':one[0]}
    rows=[]
    for name,policy in variants.items():
        a,ch=play(pl,x,{0:policy})
        rows.append(dict(name=name,action_agreement=np.mean(a[:,0]==one[0][x[:,0,0],x[:,1,0]]),
                         **metrics(a,ch,y,PRICE)))
    save('heuristics.csv',rows)
    # Weight and price generalization with the same underlying conditional tables.
    rows=[]
    for w in np.arange(1,10)/10:
        planner=Planner(mod,w)
        targets=outcome(te,ids,scale,w)
        opt=planner.solve(PRICE)[0]
        for name,policy in [('one',opt),('slide',planner.solve(PRICE,1,(0,2))[0]),
                ('press',planner.solve(PRICE,1,(1,3))[0]),('fixed_mixed_policy',one)]:
            a,ch=play(planner,x,policy)
            rows.append(dict(w=w,name=name,**metrics(a,ch,targets,PRICE)))
    save('weights.csv',rows)
    print('branch, heuristic and task checks complete')

def permute_slide(x,seed):
    # Keep the histogram within each memory exactly unchanged.
    rng=np.random.default_rng(seed)
    z=x.copy()
    for k in range(4):
        i=np.where(x[:,0]==k)[0]
        z[i,1]=rng.permutation(x[i,1])
        assert np.array_equal(np.sort(z[i,1]),np.sort(x[i,1]))
    return z

def reliability(pl,x,y,actions):
    r=[]
    for a in range(2):
        idx=np.where(actions==a)[0]
        old=pl.mean[0][x[idx,0]]
        new=pl.mean[1<<a][x[idx,0]*B+x[idx,a+1]]
        delta=new-old
        r.append(np.clip(delta@(y[idx]-old)/max(1e-9,delta@delta),0.,1.))
    return r

def revise(pl,r):
    # Shrink each posterior innovation. One purchase only, so no mask of size 2 is read.
    post=copy.deepcopy(pl.model)
    for a in range(2):
        u=np.repeat(post.mean[0],B,axis=0)
        post.mean[1<<a]=u+(post.mean[1<<a]-u)*r[a]
    return Planner(post,.5)

def calibration():
    tr,va,te,scale=bank()
    mod=Model(tr,scale,1)
    pl=Planner(mod,.5)
    obs,ids=episodes(te,32768,8341)
    x=pack(obs,mod.bounds,1).reshape(-1,2,3)
    y=outcome(te,ids,scale,.5)
    rows=[]
    for broken in (False,True):
        z=x.copy()
        if broken:
            for j in range(2):
                z[:,j]=permute_slide(x[:,j],1910+j)
        def score(size,rep,r):
            q=revise(pl,r)
            d,v=q.solve(PRICE)
            a,ch=play(q,z,d)
            rows.append(dict(broken=int(broken),size=size,rep=rep,r_slide=r[0],r_press=r[1],
                             **metrics(a,ch,y,PRICE)))
        score(0,0,[1.,1.])
        score(-1,0,[0.,0.])
        score(-2,0,[0. if broken else 1.,1.])
        for rep in range(32):
            rng=np.random.default_rng(8100+rep)
            a=va[rng.permutation(len(va))]
            raw=sense(a[:,[3,4,5,9,10]],rng)
            cx=pack(raw,mod.bounds,1)
            if broken:
                cx=permute_slide(cx,2100+rep)
            target=(a[:,[6,8]]/scale).mean(1)
            who=rng.integers(0,2,len(a))
            for n in (16,64,256,512):
                clipped=cx[:n].copy()
                clipped[np.arange(n),2-who[:n]]=-1000
                r=reliability(pl,clipped,target[:n],who[:n])
                score(n,rep,r)
    save('reliability.csv',rows)
    print('sensor failure checks complete')

if __name__=='__main__':
    check()
    calibration()
