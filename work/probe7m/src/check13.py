"""Independent direct enumeration vs factorized belief, plus identifiability and draw audits."""
from analysis13 import *
import itertools
from search13 import Search
def brute():
    world=World(1435009,1,['G32'])
    m=Search(1)
    args=np.array(list(itertools.product(range(4),range(8),range(2),range(5),range(5),range(5))))
    a,j,b=args[:,:3].T
    effects=BINS[args[:,3:]]
    mass=PRIOR[args[:,3:]].prod(1)/64
    rng=np.random.default_rng(1439507)
    null=1.
    errs=np.zeros(4)
    q=np.arange(len(args))
    for t in range(240):
        x=world.offer(t)
        if t%24==0:
            by_rule=m.information(x)[0]
            for c,f,r in itertools.product(range(4),range(9),range(3)):
                xx=x[0].copy()
                if f<8:xx[f]^=1
                alpha=flag(BASE[c]+effects[:,r]*((a==c)&(xx[j]==b)))
                pi=flag(BASE[c])
                den=null+mass.sum()
                total=(null*pi+mass@alpha)/den
                score=(hb(total)-(null*hb(pi)+mass@hb(alpha))/den)*(.5 if r==0 else 1.)
                errs[0]=max(errs[0],abs(by_rule[c,f,r]-score))
            pred=m.predict(world.hold)[0]
            for h,xx in enumerate(world.hold[0]):
                for c in range(4):
                    mask=(a==c)&(xx[j]==b)
                    mu=mass[mask]@effects[mask]/(mass.sum()+null)
                    errs[1]=max(errs[1],np.abs(mu-pred[h,c]).max())
        c,r,f=m.propose(x,'active',rng.random((1,108)))
        x=flipped(x,f)
        y=world.observe(t,x,c,r)
        alpha=flag(BASE[c[0]]+effects[:,r[0]]*((a==c[0])&(x[0,j]==b)))
        pi=flag(BASE[c[0]])
        prob=(mass@alpha+null*pi)/(mass.sum()+null)
        errs[2]=max(errs[2],abs(prob-m.forecast(x,c,r)[0]))
        if y[0]!=-1:
            mass*=alpha if y[0] else 1-alpha
            null*=pi if y[0] else 1-pi
        m.update(t,x,c,r,y)
        errs[3]=max(errs[3],abs(np.log(m.bf[0])-np.log(mass.sum()/null)))
    assert max(errs)<1.e-9,errs
    log('8000 explicit alternatives plus old model, errors in 108 acquisitions, unseen predictions, next flag, log ratio',errs)
def blinds():
    w=World(1438001,8,MAIN)
    s,b,mate=init(w)
    _,trace=run(w,'routine',0,s,b,mate,True)
    for block in (0,1):
        for other in (2,4):
            i=8*block;j=8*(block+other)
            assert np.array_equal(trace[:,i:i+8],trace[:,j:j+8])
    log('Unforced G/R/S all receipts and choices identical for both magnitudes.')
    twin=deepcopy(w)
    twin.cause=w.shadow.copy();twin.shadow=w.cause.copy()
    _,a=run(w,'tied',0,s,b,mate,True)
    _,b0=run(twin,'tied',0,s,b,mate,True)
    np.testing.assert_array_equal(a,b0)
    # Delete unselected counterfactual readings: only the actual action and its coded receipt survive.
    _,x=run(w,'active',0,s,b,mate,True)
    class Masked:
        m=w.m;ids=w.ids;n=w.n;seed=w.seed
        def offer(self,t):return w.offer(t)
        def observe(self,t,xx,c,r):
            v=x[t-PILOT]
            np.testing.assert_array_equal(v[:,0],c)
            np.testing.assert_array_equal(v[:,1],r)
            np.testing.assert_array_equal(xx,flipped(self.offer(t),v[:,2]))
            return v[:,3].astype(int)
        def __getattr__(self,key):
            # Scoring metadata affect neither the request nor the purchased reply.
            if key=='cause':return w.shadow
            if key=='level':return 1-w.level
            if key=='evaluate':return lambda z:(np.full(w.m,13.),)*3
            return getattr(w,key)
    _,replay=run(Masked(),'active',0,s,b,mate,True)
    np.testing.assert_array_equal(x,replay)
    log('Paired setting swap leaves restricted traces identical. Withheld labels and counterfactual responses, replayed',x.shape[:2])
def accounts():
    data=rows('records')
    assert len(data)==50688
    for r in data:
        v={k:float(a) for k,a in r.items() if k not in ('policy','case')}
        assert v['paid0']+v['paid1']+v['paid2']==v['spent']
        assert v['nscore']+v['missing']==v['spent']
        assert abs(v['cost']-.08*v['spent'])<1.e-10
        for k,h in [('short',1024),('loss',4096)]:assert abs(v[k]-v['regret']-v['cost']/h)<1.e-10
        if r['policy'] in ('active','cycle','random','tied','routine','focus','frozen','sparse'):
            assert v['spent']==v['stage']
        if r['policy']=='tied':assert v['toggle']==0
        if r['policy']=='routine':assert v['paid0']==v['spent']
        if r['policy'] in ('cycle','sparse'):assert max(v['paid0'],v['paid1'],v['paid2'])-min(v['paid0'],v['paid1'],v['paid2'])<=1
        if r['policy'].endswith('_stop'):assert v['spent']>=32 and v['spent']%16==0
    log('Ledger checks',len(data),'records. Alternative prior mass on no change =',PRIOR[2]**3)
if __name__=='__main__':brute();blinds();accounts()

