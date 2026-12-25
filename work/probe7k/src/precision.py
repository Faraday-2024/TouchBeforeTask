"""A finer measurement of an existing outcome, under frozen actions and prices."""
from prefix import *
from active import sense,pack,bank
BAND=[.05,.1,.2,.4]
def samples(raw,m,scale,seed):
    ix=np.tile(np.arange(len(raw)),48)
    code=sense(raw[ix][:,[3,4,5,9,10]],np.random.default_rng(seed))
    c,s,p=pack(code,m.bounds,1).T
    y=(raw[ix][:,[6,8]]/scale).mean(1)
    return c,s,p,y
def kernel(train,code,m,test,h):
    c,s,p,y=train
    y0=y[c==code]
    labels=np.hstack([np.eye(8)[s[c==code]],np.eye(8)[p[c==code]]])
    prior=m.pk[:,code,:].reshape(1,-1)
    # One physical object's worth of pseudocounts, independently of the number of
    # repeated noisy renderings. Each code and outcome is evaluated pointwise.
    values,where=np.unique(test,return_inverse=True)
    result=[]
    for block in np.array_split(values,max(1,len(values)//128)):
        w=np.exp(-.5*((block[:,None]-y0)/(h*y0.std()))**2)
        estimate=(w@labels+48*prior)/(w.sum(1,keepdims=True)+48)
        result.append((.95*estimate+.05*prior).reshape(-1,2,8))
    fitted=np.vstack(result)
    np.testing.assert_allclose(fitted.sum(2),1.,rtol=0,atol=1.e-10)
    return fitted[where]
def tune(train,va,m):
    c,s,p,y=va
    out=[]
    for h in BAND:
        total=[]
        for code in range(4):
            mask=c==code
            post=kernel(train,code,m,y[mask],h)
            for k,x in enumerate([s[mask],p[mask]]):
                u=m.pk[k,code,x]>0
                total.extend(np.log(post[np.arange(len(x)),k,x][u]))
        out.append(dict(band=h,loss=-np.mean(total),supported=len(total)))
    return out,min(out,key=lambda x:x['loss'])['band']
def ratio_grid(train,c0,k,signal,fb,m,h):
    # All input fields are acquired or observed. Flatten per occurrence.
    c,s,p,y=train
    prob=np.ones((len(c0),3))
    for code in range(4):
        mu=c==code
        sub=c0==code
        fitted=kernel(train,code,m,fb[sub],h)
        ix=np.flatnonzero(sub)
        prior=m.pk[k[ix],code,signal[ix]]
        prob[ix,2]=ratio(prior,fitted[np.arange(len(ix)),k[ix],signal[ix]],1.)
        for a,length in enumerate([6,24]):
            bins=np.r_[y[mu].min()-.06,np.quantile(y[mu],np.arange(1,length)/length),y[mu].max()+.06]
            bw=length+2
            tag=np.searchsorted(bins,y[mu])
            for channel,v in enumerate([s,p]):
                pk=m.pk[channel,code]
                density=np.bincount(bw*v[mu]+tag,minlength=8*bw).reshape(8,bw)/mu.sum()
                good=.975*density+.025*pk[:,None]/bw
                bad=.975*pk[:,None]*density.sum(0)+.025*pk[:,None]/bw
                chosen=ix[k[ix]==channel]
                z=np.searchsorted(bins,fb[chosen],side='right')
                loc=(signal[chosen],z)
                prob[chosen,a]=ratio(bad[loc],good[loc],1.)
    assert np.isfinite(prob).all() and (prob>0).all()
    return prob
def collect(train,h,tab,raw,scale):
    n=128
    seed=1176403
    mem,read,y,state,cut=build(tab,raw,scale,n,seed,MAIN)
    path,*_=run(tab,mem,read,y,seed,['score'])
    arm=path[:,0]
    t=np.arange(T)[:,None]
    j=np.arange(len(mem[0]))
    a,pick,req,rev,x,extra=arm.transpose(2,0,1)
    s,p=direct(a,pick,x,req,extra)
    code=mem[t,j,pick]
    feedback=y[t,j,pick]
    got=(s!=MISS)|(p!=MISS)
    k=(p!=MISS).astype(int)
    signal=np.where(p!=MISS,p,s)
    rel=np.ones((*got.shape,3))
    rel[got]=ratio_grid(train,code[got],k[got],signal[got],feedback[got],tab.lib.m,h)
    mat,delta,prior,status,_,sw=lattice()
    monitor=Observer(tab,len(j))
    dist=np.tile(prior,(3*len(j),1))
    discrepancy=0.
    for i in range(T):
        if i:
            trans=mat+delta/(1793-i) if 1024<=i<=1792 else mat
            dist=dist@trans
        # Scale all likelihoods relative to a healthy contact. Only the measured
        # channel's unavailable state replaces that contact with the independent law.
        weights=1./rel[i].T.reshape(-1)
        mask=(1+np.tile(k[i],3))[:,None]==status
        dist*=np.where(mask,weights[:,None],1.)
        dist/=dist.sum(1,keepdims=True)
        p0=monitor.observe(i,code[i],s[i],p[i],feedback[i])
        discrepancy=max(discrepancy,float(np.abs(dist[:len(j)]@sw-p0).max()))
    assert discrepancy<1.e-8,discrepancy
    print(clock(),'Original sensor model reproduced at all steps, largest discrepancy',discrepancy,flush=True)
    q=(dist@sw).reshape(3,-1)
    out=[]
    for i,name in enumerate(['coarse','fine','kernel']):
        for a0,c in enumerate(MAIN):
            sl=slice(n*a0,n*a0+n)
            val=q[i,sl]
            truth=int(c in ['fs','sf'])
            r=dict(prob=val,brier=(val-truth)**2,accuracy=half(val if truth else 1.-val),
                   reviews=(req[:,sl]>=0).sum(0),paired=got[:,sl].sum(0))
            out.extend(record(r,c,name,0))
    return out
def stats(data,verify):
    m=index(data,['coarse','fine','kernel'],128,MAIN)
    w=weights(128,1178811)
    out=[];deltas=[]
    for name,cs in [('main',MAIN),('same',['ff','ss']),('swap',['fs','sf'])]:
        vals={}
        for rule in ['coarse','fine','kernel']:
            v=vals[rule]={k:np.mean([m[c,rule][k] for c in cs],0) for k in m['ff',rule]}
            out.append(dict(group=name,policy=rule,**{k:x.mean() for k,x in v.items()}))
        for rule in ['fine','kernel']:
            for key in ['brier','accuracy']:
                gap=(vals['coarse'][key]-vals[rule][key])*(1 if key=='brier' else -1)
                deltas.append(dict(group=name,policy=rule,ref='coarse',metric=key,**ci(gap,w)))
    table('precision_summary',out,verify,'diagnostics')
    table('precision_paired',deltas,verify,'diagnostics')
def main():
    verify='--verify' in sys.argv
    if not verify:assert not Path('diagnostics/precision.csv').exists()
    lib,va,raw,scale=load()
    tr,_,_,_=bank()
    train=samples(tr,lib.m,scale,4444)
    fitted,h=tune(train,samples(va,lib.m,scale,1172701),lib.m)
    print(clock(),'Validation only. Fixed bandwidth',h,flush=True)
    data=collect(train,h,Tables(lib),raw,scale)
    table('band',fitted,verify,'diagnostics')
    table('precision',data,verify,'diagnostics')
    stats(data,verify)
if __name__=='__main__':run_once('precision',main)
