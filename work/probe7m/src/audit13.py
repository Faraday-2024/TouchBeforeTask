"""Extra direct integration and numerical accuracy checks."""
from decision13 import Payoff, FEE
from live13 import *
def main(verify):
    c=Payoff()
    rng=np.random.default_rng(1557301)
    w=rng.dirichlet(c.pr*100.,5)
    err=0.
    for horizon in (12,24,36,48):
        scores,_=c.gains(w,horizon,False)
        for j in range(15):
            tries=horizon//int(FEE[j])
            for i in range(len(w)):
                prior=w[i]
                value=0.
                for k in range(tries+1):
                    m=c.like[:,j]
                    p=prior*math.comb(tries,k)*m**k*(1-m)**(tries-k)
                    value+=p.sum()*np.min((p/p.sum())@c.cost)
                benefit=(prior@c.cost).min()-value
                err=max(err,abs(benefit-scores[i,j]))
    assert err<1.e-11
    log('300 posterior forecast integrations, worst absolute error',err)
    arr=[]
    for d in (.16,.32):
        for f in (0.,.25,1.):
            a,b,v=solve(d,f)
            c1,c2,u=solve(d,f,size=8001)
            diff=(a!=c1[::4])|(b!=c2[::4])
            arr.append(dict(d=d,rate=f,changed=int(diff.sum()),worst=float(abs(v-u[::4]).max()),
                value=v[0],mink=np.flatnonzero(a)[0]/2000 if a.any() else '',
                maxk=np.flatnonzero(a)[-1]/2000 if a.any() else '',release=np.flatnonzero(b)[0]/2000))
    log('grid refinements',sum(r['changed'] for r in arr),max(r['worst'] for r in arr))
    # Finite horizon two steps by direct conditional quadrature, without rolling interpolation.
    for d in (.16,.32):
        for f in (0.,1.,.25):
            g=np.linspace(0.,1.,2001)
            def obs(v,future):
                q=v*flag(.40)+(1-v)*flag(.40+d)
                return q*future(v*flag(.40)/q)+(1-q)*future(v*(1-flag(.40))/(1-q))
            def last(v):return np.minimum(.08,d*(1-transition(v)))
            def open_cost(v):return d*(1-v)+f*obs(v,last)+(1-f)*last(v)
            def direct(v):return np.minimum(.08+last(v),open_cost(v))
            test=np.minimum(direct(g),.16+obs(g,direct))
            _,_,calc=solve(d,f,h=2)
            assert abs(test-calc).max()<.0001
    table('grid_check',arr,verify)
if __name__=='__main__':once('grid',main)

