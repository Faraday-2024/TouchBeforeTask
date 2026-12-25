from fleet import *
from functools import lru_cache
u=oracle(.5)
old=tree(u);probe=tree(u,27)
prior=mix(.5)
first=prior@conditional(old)
assert len(old)==6 and len(probe)==12
@lru_cache(None)
def subsequent(x):
    costs=conditional(tree(oracle(x)))
    return np.array([D@costs,B@costs])
def posterior(r):
    return (B@r[0])/(2*(prior@r[0]))
def summarize(tr,name,encode):
    tags=[encode(r)for r in tr]
    cash=prior@conditional(tr)
    params={};score=0.;entropy=0.;mass1=0.
    future=np.zeros(3)
    for label in set(tags):
        total=sum(r[0] for r,y in zip(tr,tags) if y==label)
        prob=prior@total
        x=round(.5*(B@total)/prob,13)
        params[label]=x
        score+=prob*max(x,1.-x)
        entropy+=prob*(1.+x*np.log2(x)+(1.-x)*np.log2(1.-x))
        if label==1:mass1+=prob
        a,b=subsequent(x)
        for i,w in enumerate([x,.5,1.-x]):future[i]+=prob*(w*b+(1-w)*a)
    savings=first-future
    net=16*savings-(cash-first)
    result=dict(method=name,levels=len(params),extra=cash-first,prob1=mass1,p0=params.get(0,''),p1=params.get(1,''),accuracy=score,information=entropy,
             transfer=savings[0],same=net[0],unrelated=net[1],opposite=net[2],
             breakEven=(cash-first)/savings[0] if savings[0]>1e-10 else -1.)
    return result,np.array([params[tag] for tag in tags])
def branch_records():
    rows=[]
    for a in old:
        seq=a[3];m=prior@a[0];alt=[b for b in probe if b[3][:-1]==seq]
        assert len(alt)==2
        price=(prior@conditional(alt)-prior@(a[0]*a[1]))/m
        saving=first-sum(prior@r[0]*(subsequent(round(posterior(r),13))@np.array([1-posterior(r),posterior(r)]))for r in alt)/m
        rows.append(dict(seq=seq,mass=m,extra=price,saving=saving,**{'net'+str(n):n*saving-price for n in [0,1,4,8,10,16,64]}))
    return rows
def assemble():
    rows=[];params={}
    def add(tr,name,encode):
        row,post=summarize(tr,name,encode)
        params[name]=(tr,post);rows.append(row)
    add(old,'original',lambda r:0)
    add(probe,'blank',lambda r:0)
    add(probe,'initial',lambda r:int(r[3][0]))
    add(probe,'latebit',lambda r:int(r[3][-1]))
    add(probe,'lastAction',lambda r:int(r[4][-1]))
    add(probe,'conflict',lambda r:int(r[3][0]!=r[3][-1]))
    add(probe,'badThenGood',lambda r:int(r[3][0]+r[3][-1]=='01'))
    add(probe,'full',lambda r:r[3])
    q=sorted(set(posterior(r)for r in probe))
    for k,(lo,hi) in enumerate(zip(q,q[1:])):
        add(probe,'cut'+str(k+1),lambda r:int(posterior(r)>(lo+hi)/2))
    best=max((r for r in rows if r['method'].startswith('cut')),key=lambda r:r['same'])
    params['best']=params[best['method']]
    print('best cut',best['method'])
    br=branch_records()
    menus=[]
    for n in (0,1,4,8,10,16,64):
        accepted=[r for r in br if r['net'+str(n)]>1.e-10]
        menus.append(dict(later=n,paths=' '.join(r['seq'] for r in accepted),rate=sum(r['mass']for r in accepted),
                       gain=sum(r['mass']*r['net'+str(n)] for r in accepted)))
    for name,accept in [('conditional',menus[-2]['paths'].split()),('simple',['0'])]:
        tr=[r for r in old if r[3] not in accept]+[r for r in probe if r[3][:-1] in accept]
        add(tr,name,lambda r:r[3])
        add(tr,name+'Bit',lambda r:int(28 in r[2] and r[3][-1]=='1'))
    write('codes',rows);write('branches',br);write('choice',menus)
    for r in rows:
        if r['method'].startswith('cut')and r!=best:continue
        print(r['method'],*(round(r[k],6) for k in ('extra','accuracy','transfer','same','unrelated','opposite')))
    print(menus)
    return params
def sample(tr,onsets,noise):
    # Select the policy leaf using only the measurement results at purchased times.
    n=len(onsets);hit=np.zeros(n,int);ids=np.zeros(n,int);cost=np.zeros(n)
    for k,r in enumerate(tr):
        a=np.ones(n,bool)
        for t,bit in zip(r[2],r[3]):
            obs=(onsets<t)==noise[t-1]
            a&=(obs==int(bit))
        hit+=a;ids[a]=k
        cost[a]=r[1][onsets[a]]
    assert (hit==1).all()
    return ids,cost
def validate(params):
    rng=np.random.default_rng(1918101);n=32768
    typ=rng.random(n)<.5
    def obtain():
        v=rng.random(n)
        ts=np.where(typ,np.searchsorted(B.cumsum(),v),np.searchsorted(D.cumsum(),v))
        return ts,rng.random((H,n))<ACC
    firstsample=obtain()
    methods=['original','latebit','lastAction','badThenGood','full','best','conditional','simpleBit']
    states={};total={}
    for method in methods:
        tr,post=params[method]
        ids,cost=sample(tr,*firstsample)
        states[method]=post[ids]
        total[method]=cost
    plans={p:tree(oracle(p))for p in set(np.concatenate(list(states.values())))}
    for i in range(16):
        t,noise=obtain()
        for p,tr in plans.items():
            _,cost=sample(tr,t,noise)
            for method in methods:
                total[method]+=(states[method]==p)*cost
    cases=[];sums=[]
    for k in methods:
        d=total['original']-total[k];se=d.std(ddof=1)/np.sqrt(n)
        sums.append(dict(method=k,mean=d.mean(),low=d.mean()-1.96*se,high=d.mean()+1.96*se))
        print(k,'validation',round(d.mean(),5),round(1.96*se,5))
    write('code_check',sums)
    write('batches',(dict(rep=i,kind='B' if typ[i] else 'D',**{k:total[k][i]for k in methods})for i in range(n)))
if __name__=='__main__':validate(assemble())
