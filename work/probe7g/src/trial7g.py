"""Shared tapes, measurement accounting and reporting by sequence."""
from schedule7g import *
N=64
def both(label):return [label+'_'+c for c in 'sp']
PRIMARY=['stable']+both('temp')+both('perm')+both('twice')
SHIFT=both('r100')+both('r60')
MAIN_SEED=831461
SHIFT_SEED=832337

def scene(w,m,name):
    t=np.arange(T)[:,None]
    if name=='stable':
        w.set_scene('stable')
        return np.full(w.n,-1),-1,np.zeros((T,w.n),bool),False,[]
    if name.startswith('r'):
        start,k,share,L=environment(w,m,name)
        return start,k,share>0,True,[start+L]
    w.set_scene('stable')
    k='sp'.index(name[-1])
    rng=np.random.default_rng(w.seed+782)
    start=rng.integers(639,1537 if name.startswith("twice") else 1600,w.n)
    d=t-start
    if name.startswith('temp'):
        active=(d>=0)&(d<768)
        restored=[start+768]
    elif name.startswith('perm'):
        active=d>=0
        restored=[]
    elif name.startswith('twice'):
        active=((d>=0)&(d<384))|((d>=768)&(d<1152))
        restored=[start+384,start+1152]
    else:raise KeyError(name)
    mem=w.obs[...,0]
    donor=w.bad[...,k]
    p=m.pk[k]
    c=p.cumsum(-1)
    u=np.clip(1-c[mem,donor]+p[mem,donor]*rng.random(donor.shape),0,1)
    for code in range(4):
        loc=active[...,None]&(mem==code)
        w.read[...,k][loc]=np.minimum(7,np.searchsorted(c[code],u[loc],side='right'))
    return start,k,active,False,restored

def evaluate(w,m,case,event,h,pols=POL):
    start,k,active,flip,restore=event
    t=np.arange(T)[:,None]
    j=np.arange(w.n)
    out=[]
    best=w.y.min(2)
    for i,pol in enumerate(pols):
        act,pick,audit,buy,add,s,p,rev,x,delay,ch,big,reset=h[:,i].transpose(2,0,1)
        task=act>0
        paid=audit>=0
        base=paid&(buy==0)&(add==0)
        assert np.array_equal(paid.astype(int),base.astype(int)+buy+add)
        assert np.array_equal(x==MISS,~task)
        kact=(act-1)%2
        pair=task&((act>2)==pick)
        assert not np.any((add>0)&pair)
        assert np.array_equal(s==0,((kact==0)&pair)|(audit==0))
        assert np.array_equal(p==0,((kact==1)&pair)|(audit==1))
        reg=w.y[t,j,pick]-best
        fee=PRICE*(task.astype(int)+paid)
        loss=reg+fee
        stale=np.maximum(s,p)>128
        backward=rev.astype(bool)
        wrong=backward&~(active&flip&(kact==k))
        mis=wrong&(pick!=normal_choice(m,w.obs[...,0],act,x))
        target=active&(audit==k)
        wrongway=wrong&active&(kact==k)
        daily=pair&(kact==k)
        late=active&(t>=T-768)
        data=dict(onset=start,loss=loss.mean(0),regret=reg.mean(0),fee=fee.mean(0),
             task=task.sum(0),review=base.sum(0),buy=buy.sum(0),add=add.sum(0),
             stale=stale.sum(0),ever=stale.any(0),longest=np.maximum(s,p).max(0),
             rev=backward.sum(0),wrong=wrong.sum(0),mis=mis.sum(0),anywrong=wrong.any(0),anymis=mis.any(0),
             targeted=(target*add).sum(0),late_add=(late*target*add).sum(0),
             late_task=(late&task&(kact==k)).sum(0),late_wrong=(late&wrongway).sum(0),
             late_mis=(late&mis&(kact==k)).sum(0),late_review=(late&target).sum(0),
             daily=(active&daily).sum(0),during=(active*loss).sum(0)/np.maximum(1,active.sum(0)),
             higher=(ch>0).sum(0),lower=(ch<0).sum(0),big=big.sum(0),reset=reset.sum(0),
             sum_delay=delay.sum(0),limit=(delay==128).sum(0))
        post={f:[] for f in ['post','lag','never','post_daily','post_add']}
        for end in restore:
            assert (end+384<=T).all()
            win=end+np.arange(384)[:,None]
            d=daily[win,j]
            post['post'].append(loss[win,j].mean(0))
            post['lag'].append(np.where(d.any(0),d.argmax(0),384))
            post['never'].append(~d.any(0))
            post['post_daily'].append(d.sum(0))
            post['post_add'].append((add[win,j]*(audit[win,j]==k)).sum(0))
        for f,L in post.items():data[f]=np.mean(L,axis=0) if L else np.zeros(w.n)
        out.extend(unpack(case,pol,data))
    return out

def simulate(filename='series',batches=None,n=N,pols=POL,cls=Retry):
    assert not Path('results/'+filename+'.csv').exists()
    lib,_,te,scale=load()
    tab=Tables(lib)
    rows=[]
    if batches is None:batches=[(MAIN_SEED,PRIMARY),(SHIFT_SEED,SHIFT)]
    for seed,cases in batches:
        w=World(te,lib.m,scale,n,seed)
        for case in cases:
            event=scene(w,lib.m,case)
            h=run(tab,w.obs[...,0],w.read,w.feedback,pols,cls)
            rows+=evaluate(w,lib.m,case,event,h,pols)
            del h
            print(stamp(),case,'checked',len(rows),flush=True)
    save(filename,rows)
if __name__=='__main__':execute('trial7g',simulate)

