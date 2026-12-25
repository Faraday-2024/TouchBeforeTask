from value import *
WORLDS='E B dead early late latest pulse twice spoof'.split()
priors={'E':0.,'B':.375}
def generate(seed,n,world,late=None):
    rng=np.random.default_rng(seed)
    u=rng.random(n)
    noise=rng.random((H,n));coins=rng.random((H,n))
    t=np.arange(H)[:,None]
    if world in priors or late is not None:
        law=distribution(priors[world] if late is None else late)
        cut=np.searchsorted(law.cumsum(),u)
    else:cut=np.full(n,dict(dead=H,early=4,late=24,latest=29,pulse=8,twice=8,spoof=4)[world])
    reported=t>=cut
    if world in ['pulse','twice']:reported&=(t<14)
    if world=='twice':reported|=t>=24
    good=reported if world!='spoof' else np.zeros_like(reported)
    return good,np.where(noise<ACC,reported,~reported),coins
def geometric(start,n):
    if n<=0:return []
    if n==1:return [start]
    assert n<=H-start
    ts=[]
    for i,t in enumerate(np.geomspace(1,H-start,n)):
        k=max(start+int(round(t))-1,ts[-1]+1 if ts else start)
        ts.append(min(k,H-(n-i)))
    assert len(set(ts))==n
    return ts
def fixed_schedule(name,count,seed):
    n=len(count)
    if name=='shuffle':
        score=np.random.default_rng(seed).random((H,n)).argsort(axis=0).argsort(axis=0)
        return score<count
    fixed=np.zeros((H,n),bool)
    for k in np.unique(count):
        js=geometric(1 if k<H else 0,int(k))
        fixed[np.ix_(js,np.where(count==k)[0])]=True
    return fixed
def run(tape,dp,rule,compact=False,trace=None,fixed=None):
    good,y,coins=tape
    n=good.shape[1];kind=rule[0]
    p=np.zeros(n);active=np.ones(n,bool);ins=[];acts=[];post=[];pre=[]
    if kind=='log':times=set(geometric(*rule[1:]))
    for t,h in enumerate(dp.haz):
        if fixed is not None:a=fixed[t]
        elif kind in ('full','roll','last','cap'):
            a=dp.delta(t,p,'last' if kind=='cap' else kind)>1.e-10
            if kind=='cap':
                a&=active
                active&=~a
        elif kind=='gate':
            lo,hi,skip=rule[1:]
            a=(p>=lo)&(p<=hi)&(H-t>skip)
        elif kind=='random':a=coins[t]<rule[1]
        else:
            buy=False
            if kind=='log':buy=t in times
            if kind=='clock':buy=t>=rule[2] and (t-rule[2])%rule[1]==0
            a=np.full(n,buy)
        z=np.where(a,update(p,y[t]),p)
        act=(z>.5+1.e-11)&(kind!='protect')
        if trace is not None:
            trace.append(dict(t=t+1,good=int(good[t,0]),p=p[0],ask=int(a[0]),bit=int(y[t,0]) if a[0] else -1,after=z[0],
                              release=int(act[0]),roll=dp.delta(t,p[0],'roll'),full=dp.delta(t,p[0],'full')))
        ins.append(a);acts.append(act);post.append(z);pre.append(p)
        p=step(z,h)
    ask=np.array(ins);release=np.array(acts)
    cost=np.where(release,2*(~good),1)
    loss=(cost+C*ask).mean(0)
    if compact:return loss.mean()
    z=np.array(post);p=np.array(pre)
    before=(~good)&(good.cumsum(0)==0)
    first=before.sum(0)
    spell=good & (((~good)&~before).cumsum(0)==0)
    width=spell.sum(0)
    seen=ask&good
    cross=(p<.90-1e-10)&(z>=.90-1e-10)&ask
    strict=cross&good
    delay=np.where((cross&spell).any(0),(cross&spell).argmax(0)-first+1,width)
    assert (delay>=0).all() and (delay<=width).all()
    count=ask.sum(0)
    return dict(loss=loss,task=cost.mean(0),fee=C*count/H,count=count,first=np.where(count,ask.argmax(0)+1,0),
                last=np.where(count,H-ask[::-1].argmax(0),0),actual=good.any(0),buyAny=seen.any(0),strict=strict.any(0),
                high=((z>=.9-1e-10)&good).any(0),alarm=((z>=.9-1e-10)&~good).any(0),badAct=(release&~good).sum(0),
                use=(release&good).sum(0),width=width,delay=delay,second=(seen[24:]).any(0),
                preFee=(before&ask).sum(0)*C/H,switch=first+1,postEnd=z[-1],spend25=ask[24:].sum(0))
def candidates():
    for gap in [1,2,3,4,5,6,8,10,12,16,20,24,32]:
        for start in range(1,gap+1):yield ('clock',gap,start)
    for k in (1,2,3,4,5,6,8,10,12,16,20,24,32,48,64,96,128):yield ('random',1./k)
    for lo in (.1,.2,.25,.3,.35,.4,.45,.5):
        for hi in (.5,.55,.60,.65,.7,.75,.80,.90):
            for skip in (0,3,5,8,12):yield ('gate',lo,hi,skip)
    for n in range(1,10):
        for start in (1,2,4,6,8,10,12,16,20,23):yield ('log',start,n)
def select(dp,tape,label,out):
    choices={}
    for rule in candidates():
        cost=run(tape,dp,rule,True)
        out.append(dict(prior=label,policy=rule[0],parameters=' '.join(map(str,rule[1:])),loss=cost))
        if rule[0] not in choices or choices[rule[0]][0]>cost:choices[rule[0]]=(cost,rule)
    print(label,choices,flush=True)
    return [pair[1] for pair in choices.values()]
def atlas(solvers):
    rows=[];points=[]
    for label,dp in solvers.items():
        p=0.
        for t,h in enumerate(dp.haz):
            for method in dp.path:
                bands=dp.bounds(t,method)
                left,right=dp.path[method][t]
                rows.append(dict(prior=label,t=t+1,policy=method,hazard=h,p=p,wait=left(p),pay=right(p),delta=dp.delta(t,p,method),
                                 ranges=' '.join(f'{a:.10f}-{b:.10f}' for a,b in bands),parts=len(bands)))
                for q in np.linspace(0,1,101):
                    points.append(dict(prior=label,t=t+1,policy=method,p=q,wait=left(q),pay=right(q)))
            p=step(p,h)
    write('policy',rows);write('points',points)
def save_raw(out):
    import itertools
    def rows():
        for (w,z,policy),v in out.items():
            for i in range(len(v['loss'])):
                yield dict(world=w,prior=z,policy=policy,rep=i,**{k:x[i].item() for k,x in v.items()})
    it=rows()
    with Path('results','raw.csv').open('x',encoding='utf8',newline='') as f:
        head=next(it);w=csv.DictWriter(f,fieldnames=list(head));w.writeheader()
        w.writerows(itertools.chain([head],it))
if __name__=='__main__':
    solvers={key:Solver(risks(distribution(m)))for key,m in priors.items()}
    atlas(solvers)
    v=[];rules={};tr=[]
    for label,dp in solvers.items():
        rules[label]=[(k,)for k in ('full','roll','last','cap','blind','protect')]+select(dp,generate(1910101,1536,label),label,v)
    write('validation',v)
    out={};means=[]
    for w in WORLDS:
        tape=generate(1916101,4096,w)
        for label,dp in solvers.items():
            for rule in rules[label]+[('shuffle',),('geometric',)]:
                k=rule[0]
                trace=[] if w=='late' and k in ('roll','full','last','gate')else None
                fixed=None
                if k in ('shuffle','geometric'):
                    counts=out[w,label,'full']['count']
                    fixed=fixed_schedule(k,counts,1917101)
                    assert (fixed.sum(0)==counts).all()
                bag=run(tape,dp,rule,trace=trace,fixed=fixed)
                out[w,label,k]=bag
                if trace is not None:tr.extend(dict(prior=label,policy=k,**r) for r in trace)
                if w=='spoof':
                    for col in ('count','first','last','postEnd','spend25'):
                        assert np.array_equal(bag[col],out['early',label,k][col])
                means.append(dict(world=w,prior=label,policy=k,**{j:r.mean() for j,r in bag.items()}))
            print(w,label,*['%s %.4f %.3f %.3f %.3f'%(s['policy'],s['loss'],s['count'],s['buyAny'],s['strict'])for s in means[-12:] if s['policy'] in ('full','roll','gate')],flush=True)
    write('means',means);write('trace',tr)
    save_raw(out)
