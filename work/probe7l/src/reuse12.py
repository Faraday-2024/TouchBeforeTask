"""A previsible exploration floor makes post-selection correction feasible."""
from order12 import *
NEW=['reuse','floor4','floor8','floor16','uncorrected','tilt']
def multiplier(q,p,hit,d):
    assert ((p>=q)&(p<=1.)&(q>0.)).all()
    return 1.+(.8*q)*(hit*d/p-.015)
def compare(s,cal,seq,cut,n,offset,seed):
    rng=np.random.default_rng(seed+317)
    m=len(cut)
    prior=np.full((len(NEW),m),.5)
    amount=np.zeros_like(prior)
    belief=np.ones_like(prior)
    alarm_step=np.full(prior.shape,H,int)
    signs=(cal.lik[:,:,1,:]>cal.lik[:,:,0,:]).reshape(-1)
    fields='loss fee error audits extra net_A net_B gain_evidence peak late'.split()
    z={k:np.zeros_like(prior) for k in fields}
    for t in range(H):
        alive=alarm_step==H
        q=np.select([belief>=8,belief>=3,belief>=1.5],[1.,1/4,1/8],default=1/16)
        q[1]=1/4;q[2]=1/8;q[3]=1/16;q[5]=1/4
        f=seq[t,:,0]
        initial=s.now[np.rint(prior*(len(s.g)-1)).astype(int),f]
        prob=np.where(initial==1,1.,q)
        prob[-1,signs[f]]=1.
        u=np.tile(rng.random(n),len(WORLD))
        audit=alive&(u<prob)
        act=np.where(alive,np.where(audit,1,initial),0)
        assert np.array_equal(act==1,audit)
        received=np.where(act==1,seq[t,:,1],np.where(act==2,seq[t,:,2],0))
        label,post=observe(s,f,prior,act,received)
        label[~alive]=0
        prior=tick(post)
        d=np.where(audit,signs[f].astype(int)-signs[(f//8)*8+received].astype(int),0)
        factor=multiplier(q,prob,audit,d)
        assert (factor>.1879).all()
        factor[4]=np.where(audit[4],1.+.8*(d[4]-.015),1.)
        amount=(amount+1./H)*factor
        belief=np.where(alive,amount+(H-t-1)/H,belief)
        alarm_step[alive&(belief>=20)]=t
        y=seq[t,:,3]
        err=label!=y
        fee=PRICE*(1.+(act>0))
        z['loss']+=(err+fee)/H
        z['fee']+=fee/H
        z['error']+=err/H
        z['audits']+=audit
        z['extra']+=act>0
        z['net_A']+=(act==1)&(initial!=1)
        z['net_B']+=(act==2)&(initial!=2)
        z['gain_evidence']+=audit*d
        z['peak']=np.maximum(z['peak'],belief)
        z['late']+=(err+fee)*(t>=cut)/(H-cut)
    fired=alarm_step<H
    z['alarm']=fired
    z['early']=alarm_step<cut
    z['detected']=fired&(alarm_step>=cut)
    z['delay']=np.where(z['detected'],alarm_step-cut+1,H-cut)
    z['time']=alarm_step
    assert np.array_equal(z['alarm'],z['early']|z['detected'])
    np.testing.assert_allclose(z['fee'],PRICE*(1+z['extra']/H),rtol=0,atol=1e-12)
    np.testing.assert_allclose(z['loss'],z['fee']+z['error'],rtol=0,atol=1e-12)
    out=[]
    for i,name in enumerate(NEW):
        for j,c in enumerate(WORLD):
            sl=slice(j*n,(j+1)*n)
            out.extend(record({k:x[i,sl] for k,x in z.items()}|dict(cut=cut[sl]),c,name,offset))
    return out
def verify_bound():
    # Every possible indicator pair and each sampling propensity, both selected and unselected.
    for q in (1.,.25,.125,.0625):
        for p in (1.,q):
            for d in (-1,0,1):
                a=multiplier(np.array(q),np.array(p),True,d)
                b=multiplier(np.array(q),np.array(p),False,0)
                assert min(a,b)>=.188-1e-12
                assert abs(p*a+(1-p)*b-(1+.8*q*(d-.015)))<1e-12
    print('Conditional expectations and minimum factors checked.')
def run_reuse(verify):
    verify_bound()
    tab,cal,raw,scale=setup()
    s=strategy(cal)
    data=[]
    for batch in range(2):
        seed=1315103+batch*1000
        seq,cut,_=scenarios(tab,cal,raw,seed,128)
        data+=replay(s,cal,seq,cut,128,128*batch)
        data+=compare(s,cal,seq,cut,128,128*batch,seed)
        print(clock(),'validated',batch,flush=True)
    groups={'mixture':['swap','missing'],**{c:[c] for c in WORLD}}
    z,p=aggregate(data,NEW+METHODS,256,groups,1319101,[('reuse',x) for x in NEW[1:]+METHODS]+
        [('tilt','selected'),('adaptive','each4')],['loss','error','fee','net_A','delay','detected','alarm'],'reuse')
    for r in z:
        if r['group']!='missing':
            for key in ['delay','detected','early']:r[key]=''
    p=[r for r in p if r['group']=='missing' or r['metric'] not in ('detected','delay')]
    for a,b in [('reuse',data),('reuse_summary',z),('reuse_paired',p)]:table(a,b,verify)
if __name__=='__main__':run_once('reuse',lambda:run_reuse('--verify' in sys.argv))

