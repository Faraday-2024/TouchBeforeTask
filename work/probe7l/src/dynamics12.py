"""Choice to check a second surface for the value of subsequent diagnosis. No outcome labels."""
from diagnose12 import *
from stats12 import aggregate
H=1024
N0=128
WORLD=['same','swap','fast','rare','missing']
RULE=['look64','now','alwaysB','none','onlyA','reset','discount']
EVERY=[2,4,8,16,32]
WHEN=[2,4,8,16]
RULE+=['every'+str(d) for d in EVERY]+['alarm'+str(d) for d in WHEN]
PRIOR=np.array([[.5,.47,.015,.015],[.5,.015,.47,.015]])
P_CHANGE=1/256
def tick(p):return p+(1.-2.*p)*P_CHANGE
def equations(cal):
    # Context f = 8 * (2*channel+rank) + first bin, action stop/A/B, new bin, mode, final label.
    law=np.zeros((32,3,8,2,3))
    for k,r in np.ndindex(2,2):
        first,later=probabilities(cal,k,r)
        obs=np.zeros((3,4,8))
        obs[0,:,0]=1
        obs[1:]=later
        joint=np.einsum('hx,ahy,mh,hd->xaymd',first,obs,PRIOR,np.eye(3)[LABEL])
        law[8*(2*k+r):8*(2*k+r+1)]=joint
    totals=law.sum(-1)
    np.testing.assert_allclose(totals[:,:2,:,:,].take(0,axis=3),totals[:,:2,:,:,].take(1,axis=3),rtol=0,atol=1e-14)
    np.testing.assert_allclose(totals.sum((0,2)),4.,atol=1e-13)
    return law
def strategy(cal,points=1001):
    law=equations(cal)
    g=np.linspace(0.,1.,points)
    one=g[:,None,None,None]
    risk=np.empty((points,32,3))
    # Unnormalized risk includes probability of seeing the first bin.
    for a in range(3):
        y=(1-one)*law[None,:,a,:,0]+one*law[None,:,a,:,1]
        risk[:,:,a]=(y.sum(-1)-y.max(-1)).sum(-1)
    chance=law[:,0,0,0].sum(-1)
    risk[:,:,1:]+=PRICE*chance[None,:,None]
    disc=risk.copy();disc[:,:,2]-=.5*PRICE*chance
    discount=disc.argmin(2)
    b=law[:,2].sum(-1)
    denom=(1-one[...,0])*b[None,:,:,0]+one[...,0]*b[None,:,:,1]
    bp=one[...,0]*b[None,:,:,1]/denom
    assert (denom>0).all()
    np.testing.assert_allclose(denom.sum(2),np.broadcast_to(chance,(points,32)),atol=1e-13)
    loc=tick(bp)*(points-1)
    ix=np.floor(loc).astype(int)
    delta=loc-ix
    old=np.zeros(points)
    for horizon in range(1,65):
        base=np.interp(tick(g),g,old)
        cont=old[ix]*(1-delta)+old[ix+1]*delta
        edge=np.sum(denom*(cont-base[:,None,None]),axis=2)
        cur=risk.copy()
        cur[:,:,2]+=edge
        old=PRICE+base+cur.min(2).sum(1)/4
        if horizon==1:
            np.testing.assert_array_equal(cur.argmin(2),risk.argmin(2))
            assert np.allclose(edge,0)
        # Future information can only help away from discretization boundaries.
        assert edge.max()<1.e-7
    return NS(law=law,look=cur.argmin(2),now=risk.argmin(2),discount=discount,
        risk=risk,edge=edge,g=g,v=old)
def scenarios(tab,cal,raw,seed,n):
    rng=np.random.default_rng(seed)
    # Each episode has two independent contact opportunities per surface.
    length=H*n*2
    phys=reference_stream(tab,cal,raw,seed,(length+T-1)//T,False)
    phys=phys.reshape(-1,2,2,3)[:length].reshape(H,n,2,2,2,3)
    ch=rng.integers(0,2,(H,n))
    rank=rng.integers(0,2,(H,n))
    start=np.arange(n)%2
    cut=rng.integers(320,641,n)
    t=np.arange(H)[:,None]
    after=t>=cut
    const=np.tile(start,(H,1))
    swapped=const^after
    fast=const^((t//128)%2)
    hist=[const,swapped,fast,swapped,swapped]
    u=rng.random((H,n))
    j=np.arange(n)[None,:]
    worlds=[]
    for c,context in zip(WORLD,hist,strict=True):
        match=np.where(context==0,.47,.015)
        pglobal=np.where(after&(c=='missing'),.015,match)
        pbrief=np.where(after&(c=='missing'),.47,.015)
        v=(u-.85)/.3+.5 if c=='rare' else u
        tag=np.where(v<.5,0,np.where(v<.5+pglobal,1,np.where(v>=1-pbrief,3,2)))
        head=phys[t,j,0,ch,rank,(tag!=0).astype(int)]
        a=phys[t,j,1,ch,rank,((tag==1)|(tag==2)).astype(int)]
        b=phys[t,j,1,ch,1-rank,(tag==1).astype(int)]
        worlds.append(np.stack([8*(2*ch+rank)+head,a,b,LABEL[tag],context],2))
    assert np.array_equal(worlds[0][:,:,:2],worlds[1][:,:,:2])
    assert np.array_equal(worlds[0][:,:,:2],worlds[2][:,:,:2])
    assert np.array_equal(worlds[0][:,:,0],worlds[4][:,:,0])
    return np.concatenate(worlds,axis=1),np.tile(cut,len(WORLD)),np.tile(start,len(WORLD))
def recommend(s,f,prior,t,alarmcount,alarm):
    j=np.rint((len(s.g)-1)*prior).astype(int)
    myopic=s.now[j,f]
    act=myopic.copy()
    act[0]=s.look[j[0],f]
    act[2]=2;act[3]=0;act[4]=1
    act[6]=s.discount[j[6],f]
    for a,d in enumerate(EVERY):
        if (t+1)%d==0:act[7+a]=2
    for a,d in enumerate(WHEN):
        act[7+len(EVERY)+a,alarm&(alarmcount%d==0)]=2
    return act,myopic
def observe(s,f,prior,act,x):
    p=s.law[f,act,x]
    w=p[:,:,0,:]*(1-prior[:,:,None])+p[:,:,1,:]*prior[:,:,None]
    label=w.argmax(2)
    posterior=(p[:,:,1,:].sum(2)*prior)/w.sum(2)
    return label,posterior

def test_run(s,cal,sequence,cuts,initial,n):
    m=sequence.shape[1]
    fields='loss fee error extra A B added stopped regreterror oldconfidence wrong alert delay censored right128 last128 loss128 extra128 endgood'.split()
    v={k:np.zeros((len(RULE),m)) for k in fields}
    v['delay'][:]=H-cuts
    v['censored'][:]=1
    prior=np.full((len(RULE),m),.5)
    alarmcount=np.zeros(m,int)
    signs=(cal.lik[:,:,1,:]>cal.lik[:,:,0,:]).reshape(-1)
    for t in range(H):
        f=sequence[t,:,0]
        alarm=signs[f]
        alarmcount+=alarm
        act,now=recommend(s,f,prior,t,alarmcount,alarm)
        # Only the simulator can select a response. The controller receives x alone.
        x=np.where(act==2,sequence[t,:,2],np.where(act==1,sequence[t,:,1],0))
        label,post=observe(s,f,prior,act,x)
        if t==0:
            assert np.array_equal(prior[0],prior[1])
        if t<320:assert np.array_equal(post[:,:n],post[:,n:2*n])
        # The next belief is computed before the scorer reads even a single outcome.
        prior=tick(post)
        prior[5]=.5
        assert np.abs(post[3:5]-.5).max()<1.e-9
        y,context=sequence[t,:,3:].T
        err=label!=y
        price=PRICE*(1.+(act!=0))
        loss=price+err
        accuracy=np.where(context==1,post,1-post)
        last=t>=H-128
        passed=t>=cuts
        early=passed&(t<cuts+128)
        v['loss']+=loss/H
        v['fee']+=price/H
        v['error']+=err/H
        v['extra']+=(act!=0)/H
        v['A']+=(act==1)/H
        v['B']+=(act==2)/H
        v['added']+=((act==2)&(now==0))/H
        v['stopped']+=(act==0)/H
        v['regreterror']+=((post-context)**2)/H
        v['oldconfidence']+=np.where(initial==1,post,1-post)*(t<cuts)/cuts
        v['wrong']+=half(1-accuracy)/H
        v['alert']=np.maximum(v['alert'],accuracy<=.1+1e-12)
        hit=(accuracy>=.9-1.e-12)&passed&(v['censored']>0)
        v['delay']=np.where(hit,t-cuts+1,v['delay'])
        v['censored'][hit]=0
        v['right128']+=half(accuracy)*early/128
        v['last128']+=half(accuracy)*last/128
        v['loss128']+=loss*early/128
        v['extra128']+=((act>0)&early)/128
        v['endgood']=accuracy
    np.testing.assert_allclose(v['fee'],PRICE*(1+v['extra']),atol=1e-12,rtol=0)
    np.testing.assert_allclose(v['loss'],v['fee']+v['error'],atol=1e-12,rtol=0)
    out=[]
    for i,rule in enumerate(RULE):
        for j,c in enumerate(WORLD):
            sl=slice(j*n,(j+1)*n)
            out.extend(record({k:x[i,sl] for k,x in v.items()},c,rule,0))
    return out
def main_dyn(verify):
    tab,cal,raw,scale=setup()
    s=strategy(cal)
    print(clock(),'rolling expected loss for 64 diagnoses',s.v[500])
    seq,cut,initial=scenarios(tab,cal,raw,1288701,N0)
    print(clock(),'identical A/A environments checked')
    data=test_run(s,cal,seq,cut,initial,N0)
    groups={'main':['same','swap'],**{c:[c] for c in WORLD}}
    z,p=aggregate(data,RULE,N0,groups,1289701,[('look64',x) for x in RULE[1:]],
        ['loss','fee','error','extra','loss128','regreterror','delay','alert'],'dynamic')
    for r in z:
        if r['group'] in ('missing','fast'):
            for key in ['delay','censored','right128','extra128','loss128']:r[key]=''
        if r['group']=='missing':
            for key in ['regreterror','wrong','endgood','last128','alert']:r[key]=''
    p=[r for r in p if (r['group'] not in ('missing','fast') or r['metric'] in ('loss','fee','error','extra'))]
    grid=[]
    for j,prob in enumerate(s.g):
        for k in range(4):
            sl=slice(8*k,8*k+8)
            show=lambda a:''.join('-AB'[i] for i in a[j,sl])
            grid.append(dict(p=prob,channel=k//2,rank=k%2,now=show(s.now),look64=show(s.look)))
    for a,b in [('dynamic',data),('dyn_summary',z),('dyn_paired',p),('grid',grid)]:table(a,b,verify)
if __name__=='__main__':run_once('dynamic',lambda:main_dyn('--verify' in sys.argv))

