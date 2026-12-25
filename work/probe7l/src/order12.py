"""Testing a restriction common to all persistent explanations, with precommitted audits."""
from dynamics12 import *
METHODS=['adaptive','never','each1','each4','each8','each16','each32','selected','incidental']
R=len(METHODS)
def update(active,t,marked,d):
    factor=np.where(marked,1.+.8*(d-.015),1.)
    assert (factor>=0).all()
    active=(active+1./H)*factor
    return active,active+(H-t-1)/H
def replay(s,cal,seq,cut,n,offset):
    m=len(cut)
    prior=np.full((R,m),.5)
    amount=np.zeros_like(prior)
    belief=np.ones_like(prior)
    alarm_step=np.full((R,m),H,int)
    last=np.full((R,m),-1,int)
    signs=(cal.lik[:,:,1,:]>cal.lik[:,:,0,:]).reshape(-1)
    fields='loss fee error audits extra net_A net_B gain_evidence peak late'.split()
    z={k:np.zeros_like(prior) for k in fields}
    for t in range(H):
        # Precommit BEFORE viewing any feature, current bin, or realization.
        alive=alarm_step==H
        gap=np.select([belief[0]>=8,belief[0]>=3,belief[0]>=1.5],[1,4,8],default=16)
        audit=np.zeros_like(alive)
        audit[0]=t-last[0]>=gap
        for i,d in enumerate((1,4,8,16,32)):audit[2+i]=(t+1)%d==0
        f=seq[t,:,0]
        a0=s.now[np.rint(prior*(len(s.g)-1)).astype(int),f]
        audit[-2]=signs[f]
        audit[-1]=a0[-1]==1
        audit&=alive
        last[audit]=t
        act=np.where(alive,np.where(audit,1,a0),0)
        x=np.where(act==1,seq[t,:,1],np.where(act==2,seq[t,:,2],0))
        label,post=observe(s,f,prior,act,x)
        label[~alive]=0
        prior=tick(post)
        assert (act[audit]==1).all()
        d=signs[f].astype(int)-signs[(f//8)*8+x].astype(int)
        amount,trial=update(amount,t,audit,d)
        belief=np.where(alive,trial,belief)
        new=alive&(belief>=20)
        alarm_step[new]=t
        # All scoring is done after the belief update. The actor never sees y or cut.
        y=seq[t,:,3]
        err=label!=y
        fee=PRICE*(1.+(act>0))
        z['loss']+=(err+fee)/H
        z['fee']+=fee/H
        z['error']+=err/H
        z['audits']+=audit
        z['extra']+=act>0
        z['net_A']+=(act==1)&(a0!=1)
        z['net_B']+=(act==2)&(a0!=2)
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
    assert not fired[1].any()
    np.testing.assert_allclose(z['fee'],PRICE*(1+z['extra']/H),rtol=0,atol=1e-12)
    np.testing.assert_allclose(z['loss'],z['fee']+z['error'],rtol=0,atol=1e-12)
    out=[]
    for i,name in enumerate(METHODS):
        for j,c in enumerate(WORLD):
            sl=slice(j*n,j*n+n)
            out.extend(record({k:x[i,sl] for k,x in z.items()}|dict(cut=cut[sl]),c,name,offset))
    return out
def direct():
    # Compare the recursion to an explicit mixture of products restarted at each possible time.
    rng=np.random.default_rng(1300001)
    active=0.
    restart=np.ones(H)
    peak=0.
    for t in range(H):
        mark=rng.random()<.25
        d=int(rng.integers(-1,2))
        active,b=update(active,t,mark,d)
        if mark:restart[:t+1]*=1+.8*(d-.015)
        peak=max(peak,abs(b-restart.mean()))
    assert peak<1e-10
    print('Explicit restart mixture check',peak)
def main_order(check):
    direct()
    tab,cal,raw,scale=setup()
    s=strategy(cal)
    data=[]
    for batch in range(2):
        seq,cut,_=scenarios(tab,cal,raw,1301103+batch*1000,128)
        data.extend(replay(s,cal,seq,cut,128,128*batch))
        print(clock(),'audited',batch,flush=True)
    groups={'mixture':['swap','missing'],**{c:[c] for c in WORLD}}
    z,p=aggregate(data,METHODS,256,groups,1307101,[('adaptive',x) for x in METHODS[1:]],
        ['loss','error','fee','audits','delay','detected','alarm'],'order')
    for r in z:
        if r['group']!='missing':
            for key in ['delay','detected','early']:r[key]=''
    p=[r for r in p if r['group']=='missing' or r['metric'] not in ('detected','delay')]
    for a,b in [('audit',data),('audit_summary',z),('audit_paired',p)]:table(a,b,check)
if __name__=='__main__':run_once('order',lambda:main_order('--verify' in sys.argv))

