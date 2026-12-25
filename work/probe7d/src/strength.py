"""Post-hoc static response diagnostic. No online switch or feedback here."""
from trial import *
def measure(w,act,decisions,read):
    i,j=w.obs[...,0].transpose(2,0,1)
    choice=act[i,j]
    t,r=np.nonzero(choice)
    v=np.full(choice.shape,MISS,int)
    a=choice[t,r]
    v[t,r]=read[t,r,(a>2).astype(int),(a-1)%2]
    pick=decisions[i,j,v]
    regret=np.take_along_axis(w.y,pick[...,None],axis=-1)[...,0]-w.y.min(2)
    return (regret+PRICE*(choice>0)).mean(0)
def endpoint(w,m,k,uniform,independent):
    z=w.obs[...,1:].copy()
    code=w.obs[...,0]
    raw=(w.bad if independent else z)[...,k]
    p=m.pk[k]
    cdf=p.cumsum(-1)
    u=np.clip(1-cdf[code,raw]+p[code,raw]*uniform,0,1)
    for j in range(4):
        use=code==j
        z[...,k][use]=np.minimum(7,np.searchsorted(cdf[j],u[use],side='right'))
    return z

def main():
    lib,_,te,scale=load()
    m=lib.m
    w=World(te,m,scale,128,779916)
    rng=np.random.default_rng(w.seed+782)
    start=rng.integers(639,1600,w.n)
    time=np.arange(T)[:,None]-start
    use=(time>=0)&(time<768)
    uniform=rng.random(w.obs[...,0].shape)
    boot=np.random.default_rng(779927).integers(0,w.n,(20000,w.n))
    rows=[]
    out=[]
    cuts=[]
    for k,tag in enumerate('sp'):
        ends=[endpoint(w,m,k,uniform,d) for d in [True,False]]
        for readings,kind in zip(ends,['iid_','rev_']):
            worldcase(w,m,kind+tag)
            np.testing.assert_array_equal(readings[use],w.read[use])
        broken=m.pred.copy()
        broken[k]=m.avg[:,None]
        flip=lib.pred[k]
        def empirical(pred):
            a,d=fixed_policy(m,pred)
            return np.array([measure(w,a,d,x) for x in ends])
        ignore=empirical(broken)
        full=empirical(flip)
        np.testing.assert_array_equal(ignore[0],ignore[1])
        d0,d1=full-ignore
        b0=d0[boot].mean(1)
        b1=d1[boot].mean(1)
        cross=b0/(b0-b1)
        lo,hi=np.quantile(cross,[.025,.975])
        cuts.append(dict(sensor=tag,train=lib.penalty[k,0]/lib.penalty[k].sum(),
                         test=d0.mean()/(d0-d1).mean(),lo=lo,hi=hi,
                         nonnegative_slope=(b0<=b1).sum(),outside=((cross<0)|(cross>1)).sum()))
        for rate in [0,.25,.5,.75,1]:
            pred=(1-rate)*broken+rate*flip
            for name,q,points in [('ignore',broken,ignore),('full',flip,full),
                                   ('informed',pred,empirical(pred))]:
                mix=np.array([1-rate,rate])@points
                train=score_policy(m,fixed_policy(m,q),pred)
                gap=mix-ignore[0]
                lo,hi=np.quantile(gap[boot].mean(1),[.025,.975])
                key=dict(sensor=tag,rate=rate,rule=name)
                out.append(dict(**key,train=train,test=mix.mean(),excess=gap.mean(),lo=lo,hi=hi))
                for i in range(w.n):
                    rows.append(dict(**key,rep=i,iid=points[0,i],reversed=points[1,i],loss=mix[i]))
    save('strength_series',rows)
    save('strength',out)
    save('crossover',cuts)
    print(stamp(),'Verified both endpoints against the original simulator.',flush=True)

if __name__=='__main__':main()
