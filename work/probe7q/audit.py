"""Independent single-device cost grid, exact posterior checks and a new paired simulation."""
import sys,os,csv
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import numpy as np
def read(name):
    with open('results/'+name+'.csv',encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def law(theta):
    # Distribution on replacement periods 1..32 (33 means censored).
    m=np.zeros(33);m[1:32]=.375/6*(5./6)**np.arange(31)
    if theta=='E':m*=2
    else:m[20:28]+=.375*theta/8
    m[32]=1.-m[:32].sum()
    return m
def grid(theta,N=80000,points=None):
    p=np.linspace(0,1,N+1);cost=np.zeros_like(p)
    capped=cost.copy();none=cost.copy();cur=np.minimum(1,2*(1-p))
    pos=.2+.6*p;right=.8*p/pos;left=.2*p/(1-pos)
    dist=law(theta);error=0.;inspect=[]
    for i in range(31,-1,-1):
        f=0 if i==31 else dist[i+1]/dist[i+1:].sum()
        trans=p+(1-p)*f
        def post(v):
            return 1.5+pos*np.interp(right,p,v)+(1.-pos)*np.interp(left,p,v)
        wait=cur+np.interp(trans,p,cost)
        buy=post(wait);cost=np.minimum(buy,wait)
        none=cur+np.interp(trans,p,none)
        single=post(none);delay=cur+np.interp(trans,p,capped);capped=np.minimum(delay,single)
        inspect.append(buy<wait-1e-9)
        if points is not None:
            for name,x,y in [('full',wait,buy),('roll',none,single),('last',delay,single)]:
                expected=points[i,name]
                error=max(error,abs(expected[:,0]+x[::N//100]-(32-i)).max(),abs(expected[:,1]+y[::N//100]-(32-i)).max())
    return cost[0],error,inspect[::-1]
def check():
    points=read('points')
    for label,theta in [('B',1.),('E','E')]:
        table={(t,m):np.zeros((101,2)) for t in range(32) for m in ('full','roll','last')}
        for r in points:
            if r['prior']==label:table[int(r['t'])-1,r['policy']][round(100*float(r['p']))]=[float(r['wait']),float(r['pay'])]
        c,e,_=grid(theta,points=table)
        expected=32*float(next(r for r in read('exact') if r['prior']==label and r['policy']=='full')['mean'])
        print('independent cost grid',label,c,'difference',abs(c-expected),'max difference across offers',e,flush=True)
        assert abs(c-expected)<1e-5 and e<.0004
    # Integrate each possible path using onset likelihood, independently of the belief recursion.
    mass={};checks=0
    for row in read('leaves'):
        if float(row['theta'])!=.5:continue
        w=np.ones(33);times=list(map(int,row['times'].split()))
        for t,b in zip(times,row['bits']):
            w*=np.where((np.arange(33)<t)==bool(int(b)),.8,.2)
        for label,theta in [('massB',1.),('massD',0.)]:assert abs(w@law(theta)-float(row[label]))<1e-12
        if row['force']=='0':assert times[-1]<=14 and abs(w@(law(1.)-law(0.)))<1e-12
        if row['force']=='28':
            key=int(row['bits'][-2:]=='01')
            mass[key]=mass.get(key,0)+w
            assert (float(row['post'])>.60)==bool(key)
        checks+=1
    print('verified likelihoods',checks)
    x=next(r for r in read('codes')if r['method']=='conditionalBit')
    first=grid(.5)[0]
    exact=float(next(r for r in read('menu')if r['theta']=='0.5' and r['force']=='0')['first'])
    assert abs(first-exact)<1e-5
    expected=0
    for k,w in mass.items():
        p=w@law(.5);theta=.5*(w@law(1.))/p
        assert abs(theta-float(x['p'+str(k)]))<1e-10
        expected+=p*grid(theta)[0]
    print('single bit independently valued',16*(first-expected)-float(x['extra']))
    assert abs(16*(first-expected)-float(x['extra'])-float(x['same']))<.0001
def sample(seed=1928101):
    # Fresh trajectories, no enumerated simulator trees. Actions are read from independent cost grids.
    n=65536;g=np.random.default_rng(seed);fam=g.random(n)<.5
    r=next(r for r in read('codes')if r['method']=='conditionalBit')
    params=[.5,float(r['p0']),float(r['p1'])]
    plans=[grid(x,40000)[2]for x in params]
    def draw():
        rnd=g.random(n)
        onset=np.where(fam,np.searchsorted(law(1.).cumsum(),rnd),np.searchsorted(law(0.).cumsum(),rnd))
        state=np.arange(32)[:,None]>=onset
        return state,(g.random((32,n))<.8)==state
    def execute(data,k,probe=False):
        truth,measured=data;cost=np.zeros(n);p=np.zeros(n)
        extra=np.zeros(n,bool);message=np.zeros(n,bool)
        prev=np.ones(n,bool);dist=law(params[k])
        for i in range(32):
            a=plans[k][i][np.rint(p*40000).astype(int)]
            if i==27 and probe:
                extra=~prev;a=a|extra;message=extra&measured[i]
            prev=np.where(a,measured[i],prev)
            pos=measured[i]
            z=np.where(a,np.where(pos,4*p/(1+3*p),p/(4-3*p)),p)
            cost+=1.5*a+np.where(z>.5+1.e-10,2*~truth[i],1.)
            h=dist[i+1]/dist[i+1:].sum() if i<31 else 0.
            p=z+(1-z)*h
        return cost,message,extra
    x=draw();baseline=execute(x,0)[0];replacement,m,extra=execute(x,0,True)
    diff=baseline-replacement
    charge=-diff.mean()
    for j in range(16):
        x=draw()
        diff+=execute(x,0)[0]-np.where(m,execute(x,2)[0],execute(x,1)[0])
    se=diff.std(ddof=1)/np.sqrt(n)
    print('new paired batches',n,'extra rate',extra.mean(),'first cost',charge,'bit rate',m.mean(),'saved',diff.mean(),'95%',diff.mean()-1.96*se,diff.mean()+1.96*se,flush=True)
    return diff
if __name__=='__main__':
    check();sample();print('PASS',flush=True)
