"""Finite inference tree. H = sound/global/local/brief. Decisions: continue/disable channel/isolate A."""
from policy12 import *
import itertools
SEQUENCES=[''.join(z) for z in itertools.product('AB',repeat=3)]
ARMS=['plan','greedy','stop','random','no_local','no_brief']+SEQUENCES
PROB=np.array([.5,1/6,1/6,1/6])
LABEL=np.array([0,1,2,0])
COUNT=3072
def probabilities(cal,k,r):
    a,b=cal.lik[k,r,:2],cal.lik[k,1-r,:2]
    first=a[[0,1,1,1]]
    following=np.stack([a[[0,1,1,0]],b[[0,1,0,0]]])
    return first,following
def tree(cal,k,r,model):
    head,later=probabilities(cal,k,r)
    prior=PROB.copy()
    if model=='no_local':prior[2]=0
    if model=='no_brief':prior[3]=0
    prior/=prior.sum()
    joint=prior*head.T
    # Tree indices append action * 8 + received bin. Only histories actually purchased are consulted.
    levels=[]
    for depth in range(4):
        mass=joint.sum(1)
        post=joint/mass[:,None]
        label=post@np.eye(3)[LABEL]
        alarm=label.argmax(1)
        err=1.-label.max(1)
        step=np.einsum('ij,ajb->iab',post,later)
        levels.append(NS(mass=mass,post=post,alarm=alarm,err=err,
           step=step,loss=err.copy(),take=np.full(len(err),-1,int)))
        if depth<3:joint=(joint[:,None,None,:]*later.transpose(0,2,1)).reshape(-1,4)
    return levels
def plan(levels,name):
    visits=[]
    nxt=None
    for depth in range(3,-1,-1):
        level=levels[depth]
        take=level.take.copy()
        if depth==3 or name=='stop':
            loss=level.err.copy()
        else:
            def bill(z):return PRICE+np.sum(level.step*z.reshape(-1,2,8),axis=2)
            future=bill(nxt)
            score=bill(levels[depth+1].err) if name=='greedy' else future
            if name=='random':
                take[score.mean(1)<level.err-1e-12]=2
                loss=np.where(take<0,level.err,future.mean(1))
            else:
                if name in SEQUENCES:ix=np.full(len(take),int(name[depth]=='B'))
                else:ix=score.argmin(1)
                j=np.arange(len(ix))
                take=np.where(score[j,ix]<level.err-1e-12,ix,-1)
                loss=np.where(take<0,level.err,future[j,ix])
                if name not in SEQUENCES and name!='greedy':
                    np.testing.assert_allclose(loss,np.minimum(level.err,future.min(1)),atol=1e-11)
        visits.insert(0,(take,level.alarm,level.post))
        nxt=loss
    return visits,float(PRICE+levels[0].mass@nxt)
def histories(raw,k,r):
    # Axes are round, independent tape, channel, surface, replacement, readout mode.
    a,b=raw[:,:,k,r],raw[:,:,k,1-r]
    clean=a[:,:,0,0]
    broken=a[:,:,0,1]
    second=b[:,:,0,0]
    short=clean.copy();short[0]=broken[0]
    def pair(u,v):return np.stack([u,v],axis=-1)
    grids=np.array([pair(clean,second),pair(broken,b[:,:,0,1]),pair(broken,second),
        pair(short,second),pair(a[:,:,1,0],second),pair(a[:,:,0,2],b[:,:,0,2])])
    # These identical histories cannot be distinguished by *any* processing of the named actions.
    assert np.array_equal(grids[1,:,:,0],grids[2,:,:,0])
    assert np.array_equal(grids[2,0,:,0],grids[3,0,:,0])
    assert np.array_equal(grids[2,1:,:,1],grids[3,1:,:,1])
    return grids
METRICS=['loss','error','fee','extra','startA','startB','switch','both','whole','local','none','mistake_stop','p_global','p_local']
def play(policy,grid,target,coin):
    n=grid.shape[1];j=np.arange(n)
    path=np.zeros(n,int)
    index=grid[0,:,0].astype(int)
    done=np.zeros(n,bool)
    label=np.full(n,-1,int)
    posterior=np.zeros((n,4))
    count=np.zeros(n,int);first=np.full(n,-1,int);prev=first.copy();swap=np.zeros(n,int)
    for depth,(choice,report,prob) in enumerate(policy):
        act=choice[index]
        stop=(~done)&(act<0)
        label[stop]=report[index[stop]]
        posterior[stop]=prob[index[stop]]
        done|=stop
        if done.all():break
        assert depth<3
        u=j[~done]
        chosen=np.where(act[u]==2,coin[depth,u],act[u])
        assert ((chosen==0)|(chosen==1)).all()
        path[u]=path[u]*3+chosen+1
        if depth==0:first[u]=chosen
        else:swap[u]+=chosen!=prev[u]
        prev[u]=chosen
        count[u]+=1
        index[u]=index[u]*16+chosen*8+grid[depth+1,u,chosen]
    assert (label>=0).all()
    err=label!=target
    cost=PRICE*(count+1)
    vals=np.stack([cost+err,err,cost,count,first==0,first==1,swap,
        (swap>0)|(first==1),label==1,label==2,label==0,(count==0)&err,posterior[:,1],posterior[:,2]],1)
    return path,vals
def permuted(policy,grid,target,path):
    # For each sequence of paid actions, recompute the final MAP decision without interim stopping.
    n=grid.shape[1]
    out=np.zeros((n,len(METRICS)))
    for key,num in zip(*np.unique(path,return_counts=True)):
        actions=[]
        v=key
        while v:
            actions.insert(0,int(v%3)-1);v//=3
        assert all(0<=a<=1 for a in actions)
        decisions=[(np.full(len(record[0]),actions[i] if i<len(actions) else -1,int),record[1],record[2])
            for i,record in enumerate(policy)]
        replay,vals=play(decisions,grid,target,np.zeros((3,n),int))
        assert (replay==key).all()
        out+=vals*(num/n)
    return out

LABELS=['healthy','channel','surface','brief','replaced','reversed']
MODES=ARMS+['permuted']
def distributions():
    p=np.r_[PROB,0.,0.]
    z=dict(main=p,rare=np.array([.85,.05,.05,.05,0,0]))
    z['substitute']=p[[0,1,4,3,2,5]]
    z['reverse']=p[[0,4,2,3,5,1]]
    z.update({name:np.eye(6)[i] for i,name in enumerate(LABELS)})
    return z
def simulate(tab,cal,raw):
    # One independent tape per row. Four successive encounters in a row, shared among the policies.
    response=reference_stream(tab,cal,raw,1267103,4,True).swapaxes(0,1)
    g=distributions()
    rng=np.random.default_rng(1267451)
    by_id=np.zeros((len(g),COUNT,len(MODES)))
    synopsis=np.zeros((len(g),len(MODES),len(METRICS)))
    exact=[];slices=[]
    for k,r in np.ndindex(2,2):
        receipts=histories(response,k,r)
        coin=rng.integers(0,2,(3,COUNT))
        dp=tree(cal,k,r,'plan')
        scratch=np.zeros((6,len(MODES),COUNT,len(METRICS)))
        for a,name in enumerate(ARMS):
            levels=tree(cal,k,r,name) if name in ['no_local','no_brief'] else dp
            model,expected=plan(levels,name)
            exact.append(dict(channel=k,primary=r,policy=name,own_prior_expected=expected,
                next=''.join('-AB*'[int(x)+1] for x in model[0][0])))
            for h,grid in enumerate(receipts):
                target=[0,1,2,0,2,1][h]
                path,report=play(model,grid,target,coin)
                scratch[h,a]=report
                if name=='plan':
                    perm=permuted(model,grid,target,path)
                    assert abs(perm[:,2].mean()-report[:,2].mean())<1e-12
                    scratch[h,-1]=perm
                    for key,count in zip(*np.unique(path,return_counts=True)):
                        s=''
                        tmp=int(key)
                        while tmp:s='AB'[tmp%3-1]+s;tmp//=3
                        slices.append(dict(channel=k,primary=r,world=LABELS[h],path=s or 'stop',n=count,
                            errors=int(report[path==key,1].sum())))
        for m,(name,p) in enumerate(g.items()):
            by_id[m]+=np.einsum('i,ian->na',p,scratch[:,:,:,0])/4
            synopsis[m]+=np.einsum('i,iaj->aj',p,scratch.mean(2))/4
        print(clock(),'diagnostic tree',k,r,flush=True)
    np.testing.assert_allclose(synopsis[:,:,0],by_id.mean(1),atol=1e-11)
    return by_id,synopsis,exact,slices
def tabulate(x,s):
    rng=np.random.default_rng(1269103)
    groups=list(distributions())
    diff=(x-x[:,:,:1]).transpose(1,0,2).reshape(COUNT,-1)
    # All four combinations of channel and first reference and all worlds stay in one cluster.
    estimates=np.empty((20000,diff.shape[1]))
    for lower in range(0,20000,250):
        z=rng.integers(COUNT,size=(250,COUNT))
        w=np.bincount((z+np.arange(250)[:,None]*COUNT).ravel(),minlength=250*COUNT).reshape(250,-1)
        estimates[lower:lower+250]=w@diff/COUNT
    low,hi=np.quantile(estimates,[.025,.975],axis=0).reshape(2,len(groups),len(MODES))
    sums=[];tests=[];tapes=[]
    for g,name in enumerate(groups):
        for j,p in enumerate(MODES):
            sums.append(dict(group=name,policy=p,**dict(zip(METRICS,s[g,j]))))
            if j:
                tests.append(dict(group=name,policy='plan',ref=p,metric='loss',
                    diff=s[g,j,0]-s[g,0,0],lo=low[g,j],hi=hi[g,j]))
        if g<4:
            for t in range(COUNT):
                tapes.append(dict(group=name,rep=t,**dict(zip(MODES,x[g,t]))))
    return sums,tests,tapes
def run_diag(verify):
    tab,cal,raw,scale=setup()
    x,s,exact,paths=simulate(tab,cal,raw)
    scores,tests,tapes=tabulate(x,s)
    for name,data in zip(['tree','paths','diagnosis','diag_paired','diag_loss'],[exact,paths,scores,tests,tapes]):
        table(name,data,verify)
if __name__=='__main__':run_once('diag',lambda:run_diag('--verify' in sys.argv))

