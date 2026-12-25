"""Independent computations on the saved outputs, including censored feedback paths."""
from pathlib import Path
import sys,os,math
root=Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0,str(root/'src'))
from common import *
a,b=map(pmf,calib());q=(a+b)/2
s=(a-b)/(a+b)
def joint(r):
    return .5*((1-r)*(np.outer(a,a)+np.outer(b,b))+r*(np.outer(a,b)+np.outer(b,a)))
A=joint(.05);B=joint(.95)
for r in [.05,.25,.45,.85,.95]:
    M=joint(r)
    np.testing.assert_allclose(M.sum(0),q,rtol=0,atol=1.e-15)
    np.testing.assert_allclose(M.sum(1),q,rtol=0,atol=1.e-15)
    np.testing.assert_allclose(M,np.outer(q,q)*(1.+(1-2*r)*np.outer(s,s)),rtol=0,atol=1.e-15)
assert abs(np.sum(q*abs(s))-.521294)<1.e-6
print('indistinguishable one-visit laws verified for 5 flip rates')
def trace():
    # Unnormalised weights over all 12 (transition rate,state) combinations.
    speeds=np.array([0,1/512,1/128,1/32,1/8,1/4])
    z=np.zeros((6,2));z[:,0]=1./6
    count=0;err=0.
    for row in read('live_trace'):
        p=z[:,1].sum();y=int(row['y']);k=int(row['z'])
        err=max(err,abs(float(row['h'])-speeds@z.sum(1)),abs(float(row['b'])-p))
        assert (k==-1)==(int(row['check'])==0)
        if k>=0:
            z*=np.array([A[y,k],B[y,k]])
            z/=z.sum()
            count+=1
        z=z*(1-speeds[:,None])+z[:,::-1]*speeds[:,None]
    assert err<2.e-12
    print('joint state filtering verified, max error',err,'receipts',count)
trace()
def bellman():
    target=read('live_grid')
    maxerr=0.;positions=0
    g=np.linspace(0.,1.,401)
    mass=A[None]*(1-g[:,None,None])+B[None]*g[:,None,None]
    posterior=g[:,None,None]*B/mass
    for h in sorted({float(r['h'])for r in target}):
        selected=[r for r in target if float(r['h'])==h]
        V=g*0
        for _ in range(64):
            # Direct minimization over the two current actions for each possible early count.
            good=.5+.45*(1-2*g[:,None])*s
            base=(np.minimum(good,1.-good)*q).sum(1)*.16
            oracle=.16*(q*(.5-.45*abs(s))).sum()
            no=np.interp((1.-h)*g+h*(1.-g),g,V)[:,None]*q
            pay=(mass*np.interp((1.-h)*posterior+h*(1.-posterior),g,V)).sum(2)+.01*q
            V=base-oracle+np.minimum(no,pay).sum(1)
        decisions=pay<no-1.e-11*q
        for r in selected:
            j=int(r['at']);y=int(r['y'])
            assert int(r['buy'])==decisions[j,y]
            maxerr=max(maxerr,abs(V[j]-float(r['value'])))
            positions+=1
    assert maxerr<1.e-10
    print('Bellman tests',positions,'maximum value error',maxerr)
bellman()
def evidence():
    rows=read('witness')
    clauses=[(i,v) for i in range(64) if i.bit_count()<=2 for v in range(64)if v&i==v]
    expanded=[(i,v,m) for i in range(1,64) if i.bit_count()<=3 for v in range(2) for m in [.4,.7,.95]]
    assert len(expanded)==246 and len(clauses)==73
    count=0;maxgap=0.;maxerr=0.
    for index in ('0','1'):
        sr=[r for r in rows if r['rep']==index]
        shared=[r for r in sr if r['policy']=='common']
        for tag in sorted({r['policy'] for r in sr}):
            path=shared if tag=='common' else shared+[r for r in sr if r['policy']==tag]
            x=np.array([int(r['x'])for r in path]);y=np.array([int(r['y'])for r in path]);z=np.array([int(r['z'])for r in path])
            if tag=='common':assert all(int(i).bit_count()%2==0 for i in x)
            # Reconstruct each alternative from the generative joint distribution.
            ratio={m:np.log(joint(m)[y,z]/A[y,z])for m in [.4,.7,.95]}
            logs=[]
            for mask,value,m in expanded:
                j=np.array([(int(v)&mask).bit_count()%2==value for v in x])
                logs.append(ratio[m][j].sum())
            mix=np.log(np.exp(logs).mean())
            maxerr=max(maxerr,abs(float(path[-1]['expLog'])-mix))
            # Optimize each continuous nuisance by monotone derivative bisection,
            # independently of the upper-envelope construction used in C++.
            active=np.array([((x&mask)==value)for mask,value in clauses])
            d=s[y]*s[z]
            lo=np.zeros(73);hi=lo+1
            for _ in range(48):
                t=(lo+hi)/2
                der=(-2*d*active/(1+(1-2*t[:,None])*d)).sum(1)
                lo,hi=np.where(der>0,t,lo),np.where(der>0,hi,t)
            best=(np.log((1+(1-2*t[:,None])*d)/(1+.9*d))*active).sum(1).max()
            gap=float(path[-1]['upper'])-best
            assert gap>=-1.e-10
            maxgap=max(maxgap,gap);count+=1
    assert maxerr<1.e-10
    print('extended mixture relative logs',count,'max error',maxerr,'largest upper-bound slack',maxgap)
evidence()
def counts():
    tab=read('fine_mean')
    get=lambda w,p,key:float(next(r[key]for r in tab if r['world']==w and r['policy']==p))
    for p in ['fine','coarse','threshold','strata']:
        for w in ['main','stable','slow','medium','fast']:
            assert abs(get(w,p,'loss')-get(w,p,'task')-.01*(1+get(w,p,'check')))<1e-11
    for p in ['threshold','strata']:
        fee=128*(get('main','fine','task')-get('main',p,'task'))/(get('main',p,'check')-get('main','fine','check'))
        print('fee crossover',p,fee)
    for name in ('main','live','pairs','expand','reference','strong','fine'):
        data=read(name)
        assert all(math.isfinite(float(r['loss']))for r in data)
    print('confirmed finite loss throughout all individual trials')
counts()
