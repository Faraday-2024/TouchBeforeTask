"""Main trials. Same random tapes for all policies. Only purchased outcomes enter update()."""
from testbed import *
from search13 import Search,Sparse,OLD
from copy import deepcopy
RULES=['active','tied','routine','cycle','random','focus','frozen']
CHECKS=(0,64,128,256)
def partner(hist):
    # Infer indistinguishable pairs from the visible pilot. No lookup of true features.
    same=(hist[:, :, :,None]==hist[:,:,None,:]).all(0)
    same&=~np.eye(8,dtype=bool)
    assert (same.sum(-1)==1).all()
    return same.argmax(-1)
def init(w):
    s=Search(w.m);b=Sparse(w.m)
    for t in range(PILOT):
        x=w.offer(t)
        c=np.full(w.m,t%4)
        r=np.zeros(w.m,int)
        y=w.observe(t,x,c,r)
        s.update(t,x,c,r,y)
        b.update(t,x,c,r,y)
    mates=partner(w.pattern[:PILOT]) # observed prescreen feature history
    return s,b,mates[w.ids]
def record_eval(w,model,spent,stats):
    if model is None:
        changes=np.zeros_like(w.changes)
        a=j=b=np.zeros(w.m,int)
        beta=np.zeros((w.m,3));cred=np.zeros(w.m)
    else:
        changes=model.predict(w.hold)
        a,j,b,beta,cred=model.top()
    risk,reg,take=w.evaluate(changes)
    costs=PRICE*spent
    target=category(-w.d[:,None]*np.stack([np.ones(w.m),w.avail[:,0],~(np.char.startswith(w.kind,'R')|np.char.startswith(w.kind,'S'))],1))
    cue=j==w.cause
    match=cue&(a==2+w.time)&(b==w.level)
    route=(category(beta)==target).all(1)
    exact=match&route
    bf=getattr(model,'bf',np.zeros(w.m))
    mx=getattr(model,'maxbf',np.zeros(w.m))
    def field(k):return stats[k].astype(float)
    return dict(mse=risk,regret=reg,loss=reg+costs/4096.,short=reg+costs/1024.,take=take,
        cost=np.broadcast_to(costs,(w.m,)),spent=np.broadcast_to(spent,(w.m,)),
        cue=cue,pair=cue|(j==w.shadow),condition=match,route=route,exact=exact,cred=cred,
        certain=exact&(cred>=.9),alert=mx>=20,final=bf>=20,peak=np.log(np.maximum(1,mx)),
        paid0=field('paid0'),paid1=field('paid1'),paid2=field('paid2'),toggle=field('toggle'),
        early=field('early'),middle=field('middle'),missing=field('missing'),
        qualified=field('qualified'),predsum=field('predsum'),nscore=field('nscore'),
        chosen=j,chosen_c=a,chosen_b=b,lo=beta[:,0],full=beta[:,1],side=beta[:,2])
def lines(w,rule,offset,stage,summary):
    raw=[]
    for i in range(w.m):
        raw.append(dict(case=w.kind[i],policy=rule,stage=stage,rep=offset+w.ids[i],
            target=w.cause[i],shadow=w.shadow[i],time=w.time[i],level=w.level[i],
            **{k:float(z[i]) for k,z in summary.items()}))
    return raw
def forced(c,j,b,x,mate):
    z=np.arange(len(x))
    f=np.where(x[z,j]!=b,j,mate[z,j])
    return f
def target(s,rule,t,x,mate,rng,w,top):
    n=w.n
    ids=w.ids
    i=w.i
    if rule in ('active','tied','routine'):
        return s.propose(x,rule,rng.random((n,108))[ids])
    if rule=='cycle':
        action=(np.arange(n)+t)%12
        return (action//3)[ids],(action%3)[ids],rng.integers(8,size=n)[ids]
    if rule=='random':
        return (rng.integers(4,size=n)[ids],rng.integers(3,size=n)[ids],rng.integers(9,size=n)[ids])
    assert rule in ('focus','frozen')
    c,j,b=(s.top()[:3] if rule=='focus' else top)
    f=forced(c,j,b,x,mate)
    return c,(ids+t)%3,f
def empty(m):
    return {k:np.zeros(m) for k in 'paid0 paid1 paid2 toggle early middle missing qualified predsum nscore'.split()}
def run(w,rule,offset,original,base,mate,save_trace=False):
    rng=np.random.default_rng(w.seed+709)
    s=deepcopy(original); sparse=deepcopy(base) if rule=='cycle' else None
    top=s.top()[:3]
    total=empty(w.m); stopped=np.zeros(w.m,bool)
    outputs=[];trace=[]
    if rule=='active':
        outputs+=lines(w,'pilot',offset,0,record_eval(w,s,0,total))
        outputs+=lines(w,'old',offset,0,record_eval(w,None,0,total))
    for t in range(FOLLOW):
        x=w.offer(t+PILOT)
        c,r,f=target(s,rule,t,x,mate,rng,w,top)
        new=flipped(x,f)
        assert ((new!=x).sum(1)<=1).all()
        forecast=s.forecast(new,c,r)
        y=w.observe(t+PILOT,new,c,r)
        if save_trace:trace.append(np.stack([c,r,f,y,forecast],1))
        for z in range(3):total['paid'+str(z)]+=r==z
        total['toggle']+=f<8
        total['middle']+=c>=2
        total['early']+=c%2==0
        total['missing']+=y<0
        total['qualified']+=(c==2+w.time)&(new[w.i,w.cause]==w.level)
        total['predsum']+=np.where(y>=0,(forecast-y)**2,0)
        total['nscore']+=y>=0
        s.update(t+PILOT,new,c,r,y)
        if sparse is not None:sparse.update(t+PILOT,new,c,r,y)
        spent=t+1
        checkpoint=spent in CHECKS
        do_stop=spent>=32 and spent%16==0
        if do_stop:
            freeze=((s.terminal())|(spent==FOLLOW))&~stopped
        if checkpoint or (do_stop and freeze.any()):
            result=record_eval(w,s,spent,total)
            if checkpoint:
                outputs+=lines(w,rule,offset,spent,result)
                if sparse is not None:
                    outputs+=lines(w,'sparse',offset,spent,record_eval(w,sparse,spent,total))
            if do_stop and freeze.any():
                if not stopped.any():saved={k:np.empty(w.m) for k in result}
                for k,v in result.items():saved[k][freeze]=v[freeze]
                stopped|=freeze
    assert stopped.all()
    outputs+=lines(w,rule+'_stop',offset,-1,saved)
    return outputs,np.array(trace)
def trial(seed,n,offset,names=CASES):
    w=World(seed,n,names)
    s,b,mate=init(w)
    assert np.array_equal(mate,w.match)
    data=[]
    for rule in RULES:
        z,_=run(w,rule,offset,s,b,mate)
        data+=z
        log('finished',seed,rule)
    return data
def execute(verify):
    data=[]
    for num,seed in enumerate(SEEDS):
        data+=trial(seed,32,num*32)
    table('records',data,verify)
if __name__=='__main__':once('main',execute)

