from onebit import *
from collections import defaultdict
import sys
sys.path.insert(0,str(Path.cwd()))
import audit
def joint(a,b,law,first=False):
    out=defaultdict(float)
    for left in a:
        for right in b:
            obs={};ok=True
            for leaf in (left,right):
                for t,bit in zip(leaf[2],leaf[3]):
                    if t in obs and obs[t]!=bit:ok=False
                    obs[t]=bit
            if not ok:continue
            message=int(first and 28 in right[2] and right[3][-1]=='1')
            for t,mass in enumerate(law):
                p=mass
                for step,bit in obs.items():p*=.8 if (t<step)==bool(int(bit)) else .2
                x=int(round(2*(left[1][t]-right[1][t])))
                out[message,x]+=p
    assert abs(sum(out.values())-1)<1e-10
    return out
def fold(a,b):
    res=defaultdict(float)
    for i,pr in a.items():
        for j,qr in b.items():res[i+j]+=pr*qr
    return res
def distr(tr,cases):
    final=defaultdict(float)
    for law in (B,D):
        base=joint(old,tr,law,True)
        for msg in (0,1):
            dist={x:p for (m,x),p in base.items()if m==msg}
            later={x:p for (m,x),p in joint(old,cases[msg],law).items()}
            for _ in range(16):dist=fold(dist,later)
            for x,p in dist.items():final[x]+=.5*p
    a=np.array(sorted(final))/2
    mass=np.array([final[x] for x in sorted(final)])
    mean=a@mass;sd=np.sqrt((a-mean)**2@mass)
    print('mass, mean, sd',mass.sum(),mean,sd,flush=True)
    assert abs(mass.sum()-1)<1e-9 and abs(mean-.90493742227)<1e-8
    write('law',(dict(gain=x,prob=p)for x,p in zip(a,mass)))
    v=np.random.default_rng(1933101).choice(a,1000000,p=mass)
    print('one million direct',v.mean(),v.mean()-1.96*sd/1000,v.mean()+1.96*sd/1000,flush=True)
    print('standardized errors',[(q-mean)*np.sqrt(n)/sd for q,n in [(1.1271438598632812,65536),(1.0132427215576172,262144)]])
def check(tr,cases):
    n=65536;rng=np.random.default_rng(1928101);types=rng.random(n)<.5
    def draw():
        u=rng.random(n)
        t=np.where(types,np.searchsorted(B.cumsum(),u),np.searchsorted(D.cumsum(),u))
        return t,rng.random((32,n))<.8
    data=draw()
    ids,cost=sample(tr,*data)
    bit=np.array([28 in row[2] and row[3][-1]=='1'for row in tr])[ids]
    d=sample(old,*data)[1]-cost
    for _ in range(16):
        data=draw();d+=sample(old,*data)[1]-np.where(bit,sample(cases[1],*data)[1],sample(cases[0],*data)[1])
    score=audit.sample()
    print('different bills',np.sum(score!=d),flush=True)
    assert np.array_equal(score,d)
if __name__=='__main__':
    tr=[r for r in old if r[3][-1]=='1']+[r for r in probe if r[3][-2]=='0']
    row=next(r for r in read('codes')if r['method']=='conditionalBit')
    cases=[tree(oracle(float(row['p'+str(i)])))for i in (0,1)]
    distr(tr,cases);check(tr,cases)
