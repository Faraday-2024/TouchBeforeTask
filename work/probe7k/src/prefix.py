"""Can two different temporal worlds be told apart on the evidence this policy obtains?"""
from stats11 import *
SEEDS=[1144109,1145109]
POLS=['score','single','organic','gate','cheap']
LEADS=[32,128,512,'end']
SIZE=64
def lattice():
    # State: failing channel, initial rate, never changes / not yet / changed, fault now.
    states=list(np.ndindex(2,2,3,2))
    n=len(states)
    mat=np.zeros((n,n))
    diff=np.zeros((n,n))
    start=np.zeros(n)
    types=np.zeros(n,int)
    fixed=np.zeros(n)
    changed=np.zeros(n)
    for i,(k,v,g,s) in enumerate(states):
        start[i]=1/16 if g<2 else 0.
        types[i]=(1+k)*s
        fixed[i]=g==0
        changed[i]=g!=0
        for a in [0,1]:
            for m,amount in [(g,1.),(2,0.)] if g==1 else [(g,1.)]:
                flip=1/(192 if v^(m==2) else 12)
                p=(flip if s!=a else 1.-flip)
                j=states.index((k,v,m,a))
                mat[i,j]+=amount*p
                if g==1:diff[i,j]+=(-p if m==1 else p)
    np.testing.assert_allclose(mat.sum(1),1)
    np.testing.assert_allclose(diff.sum(1),0,rtol=0,atol=1.e-12)
    return mat,diff,start,types,fixed,changed
class Observer:
    def __init__(self,tab,n):
        self.mat,self.diff,st,idx,self.fixed,self.alt=lattice()
        self.prob=np.tile(st,(n,1))
        self.mix=tab.lib.like[...,idx]
        self.edges=tab.lib.m.edges
    def observe(self,t,c,s,p,y):
        if t:
            if 1024<=t<=1792:
                self.prob=self.prob@(self.mat+self.diff/(1793-t))
            else:self.prob=self.prob@self.mat
        z=(y[:,None]>=self.edges[c]).sum(1)
        g=self.prob*self.mix[c,s,p,z]
        d=g.sum(1,keepdims=True)
        self.prob=np.divide(g,d,out=self.prob,where=d>0)
        return self.prob@self.alt
def half(score):
    return (score>.5+1e-10).astype(float)+.5*(np.abs(score-.5)<=1e-10)
def sample(tab,raw,scale,coef,seed,num):
    mem,read,y,state,cuts=build(tab,raw,scale,SIZE,seed,MAIN)
    n=mem.shape[1]
    z=Twin(tab,n,POLS)
    sched=Schedule(z,coef)
    monitor=Observer(tab,z.n)
    rows=z.ix
    ids=rows%n
    starts=cuts[ids]
    j=np.arange(SIZE)
    # f->f vs f->s, s->s vs s->f.
    left=np.concatenate([np.r_[j,3*SIZE+j]+a*n for a in range(len(POLS))])
    right=np.concatenate([np.r_[j+SIZE,2*SIZE+j]+a*n for a in range(len(POLS))])
    assert np.array_equal(starts[left],starts[right])
    divergence=np.full(len(left),T)
    usable=np.full(len(left),T)
    source=np.full(len(left),-1)
    reads=np.zeros(z.n,int)
    bill=np.zeros(z.n)
    cost=np.zeros(z.n)
    review=np.zeros(z.n,int)
    saved={d:np.full((z.n,7),np.nan) for d in LEADS}
    for t in range(T):
        act,pick,c,x,rev,eligible=choose(z,mem[t,ids],read[t],ids)
        req,anchor,due=sched.assign(z,t,c,eligible,False)
        extra=shutter(read[t],ids,pick,req)
        fb=y[t,ids,pick]
        s,p=direct(act,pick,x,req,extra)
        untouched=divergence==T
        if (untouched&(act[left]!=act[right])).any():raise AssertionError('different action before first different evidence')
        seen=(x[left]!=x[right])|(extra[left]!=extra[right])
        first=untouched&seen
        divergence[first]=t
        kind=np.where(x[left]!=x[right],0,np.where(anchor[left],1,np.where(due[left],2,3)))
        source[first]=kind[first]
        # A bin paid for but followed by the choice of the other object may carry
        # no information in this model. Check the inputs the two filters actually use.
        changed=(s[left]!=s[right])|(p[left]!=p[right])|(c[left]!=c[right])|(fb[left]!=fb[right])
        usable[(usable==T)&changed]=t
        assert not ((divergence==T)&((pick[left]!=pick[right])|(fb[left]!=fb[right]))).any()
        sched.observe(z,c,s,p,fb)
        z.advance(c,s,p,fb)
        post=monitor.observe(t,c,s,p,fb)
        same=usable==T
        if np.any(np.abs(post[left[same]]-post[right[same]])>1.e-10):raise AssertionError('observer split')
        if np.any(np.abs(z.score[left[same]]-z.score[right[same]])>1.e-10):raise AssertionError('prequential split')
        reads+=(s!=MISS)|(p!=MISS)
        review+=req>=0
        bill+=PRICE*((req>=0).astype(int)+(act>0))
        cost+=fb-y[t,ids].min(1)
        for d in LEADS:
            use=rows if d=='end' and t==T-1 else ([] if d=='end' else np.flatnonzero(t==starts+d-1))
            if len(use):
                saved[d][use]=np.column_stack([post[use],sigmoid(z.score[use]),reads[use],review[use],bill[use],
                    (cost[use]+bill[use])/(t+1),np.full(len(use),t)])
    assert (divergence>=starts[left]).all() and (usable>=divergence).all()
    out=[]
    for lead,record0 in saved.items():
        assert np.isfinite(record0).all()
        a,b=record0[left],record0[right]
        stop=a[:,6]
        assert np.array_equal(stop,b[:,6])
        same=divergence>stop
        unused=usable>stop
        vals={'identical':same,'unused':unused,'upper':1.-.5*same,'model_bound':1.-.5*unused}
        for i,tag in enumerate(['task','first','second','cheap']):vals[tag]=(~same)&(source==i)
        for i,tag in [(0,'context'),(1,'trust')]:
            vals[tag+'_same']=a[:,i]
            vals[tag+'_swap']=b[:,i]
            vals[tag+'_accuracy']=.5*(1.-half(a[:,i])+half(b[:,i]))
            vals[tag+'_brier']=.5*(a[:,i]**2+(b[:,i]-1)**2)
            assert (vals[tag+'_accuracy']<=vals['model_bound']+1.e-10).all()
        for i,tag in [(2,'contacts'),(3,'reviews'),(4,'fee'),(5,'loss')]:vals[tag]=.5*(a[:,i]+b[:,i])
        for i,z0 in enumerate(left):
            out.append(dict(lead=lead,policy=POLS[z0//n],initial='f' if z0%n<SIZE else 's',
                rep=num*SIZE+z0%SIZE,cut=int(starts[z0]),**{k:float(v[i]) for k,v in vals.items()}))
    print(clock(),seed,'prefixes, posterior identity and information bounds checked.',flush=True)
    return out
def aggregate(data,check):
    w=weights(128,1146201)
    names=list(data[0])[5:]
    scores=[]
    tests=[]
    for d in LEADS:
        v={}
        for p in POLS:
            raw=[z for z in data if z['lead']==d and z['policy']==p]
            assert len(raw)==256
            idx=np.array([z['rep'] for z in raw])
            assert (np.bincount(idx)==2).all()
            v[p]={k:np.bincount(idx,weights=np.array([z[k] for z in raw]))/2 for k in names}
            scores.append(dict(group=str(d),policy=p,**{k:x.mean() for k,x in v[p].items()}))
        for a,b in [('score','single'),('score','gate'),('score','organic'),('score','cheap'),('gate','single')]:
            for k in names:
                factor=-1 if k in ['identical','unused','context_brier','trust_brier','fee','loss'] else 1
                delta=factor*(v[a][k]-v[b][k])
                tests.append(dict(group=str(d),policy=a,ref=b,metric=k,**ci(delta,w)))
    table('prefix_summary',scores,check,'diagnostics')
    table('prefix_paired',tests,check,'diagnostics')
def main():
    check='--verify' in sys.argv
    if not check:assert not Path('diagnostics/prefix.csv').exists()
    lib,_,raw,scale=load()
    tab=Tables(lib)
    models=coefficients()
    data=[]
    for h,seed in enumerate(SEEDS):data+=sample(tab,raw,scale,models,seed,h)
    table('prefix',data,check,'diagnostics')
    aggregate(data,check)
if __name__=='__main__':run_once('prefix',main)
