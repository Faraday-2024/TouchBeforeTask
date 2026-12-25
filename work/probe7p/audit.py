"""Independent probability checks from the calibration table, not the simulator."""
from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'src')
from common import *
a,b=map(pmf,calib())
q=(a+b)*.5
s=(a-b)/(a+b)
U=.9*np.outer(s,s)
P0=np.outer(q,q)
P1=.5*(.95*(np.outer(a,a)+np.outer(b,b))+.05*(np.outer(a,b)+np.outer(b,a)))
P2=.5*(.05*(np.outer(a,a)+np.outer(b,b))+.95*(np.outer(a,b)+np.outer(b,a)))
benefit=.072*q@abs(s)
tau=1/512
T=np.array([[1-tau,tau/2,tau/2],[tau,1-tau,0],[tau,0,1-tau]])
tol=1e-10
def close(x,y):np.testing.assert_allclose(x,y,atol=tol,rtol=0)
L=np.array([P0,P1,P2]).reshape(3,-1)
def laws():
    close(P1,P0*(1+U));close(P2,P0*(1-U))
    for g in [0,.03125,.2284,.5,1.]:
        before=np.array([1-g,g/2,g/2])
        close(before@L,P0.ravel())
        for gap in (1,2,16,128,1024):
            joint=(L.T*before)@np.linalg.matrix_power(T,gap)@L
            actual=joint/np.outer(P0.ravel(),P0.ravel())
            close(actual,1+g*(1-tau)**gap*np.outer(U.ravel(),U.ravel()))
    # Two purchases on distinct partners vs the same partner in a fixed station.
    null=P0.ravel();A=P1.ravel();B=P2.ravel()
    w=.75/4
    same=(1-w)*np.outer(null,null)+.5*w*(np.outer(A,A)+np.outer(B,B))
    diff=(1-2*w)*np.outer(null,null)+.5*w*(np.outer(A+B,null)+np.outer(null,A+B))
    close(diff,np.outer(null,null))
    close(same/diff,1+w*np.outer(U.ravel(),U.ravel()))
    assert benefit*w*abs(U).max()<.01
    print('laws: 25 temporal and two channel-pair distributions, all 6561 outcomes, benefit',benefit)
# Independently randomize the median tie to make two balanced classes, then derive
# agreement probabilities directly from the two full observation tables.
z=np.minimum(1.,np.maximum(0.,(.5-np.r_[0,q.cumsum()[:-1]])/q))
agreement=np.outer(z,z)+np.outer(1-z,1-z)
p0,p1,p2=[(dist*agreement).sum() for dist in [P0,P1,P2]]
close(p0,.5);close(p1+p2,1.)
def offers():
    rows=read('offers')
    for r in rows:
        g=(1-float(r['dead']))/int(r['channels'])
        n=int(r['n']);h=int(r['horizon'])
        u,x,y=map(lambda p:pmf(p,n),(p0,p1,p2))
        joint=np.vstack(((1-g)*u,.5*g*x,.5*g*y))
        mass=joint.sum(0)
        post=joint/mass
        exp=(np.maximum(0.,benefit*abs(post[1]-post[2])-.01)*mass).sum()
        close((h-n)*exp-.02*n,float(r['gain']))
        val=(np.maximum(0.,benefit*g*abs(U)-.01)*P0).sum()
        close((h-1)*val-.02,float(r['fullPair']))
    print('static offers',len(rows),'agreement',p1)
def triangular(g,d,n=96):
    # Barycentric form with four corners, zero weight on the unused one.
    x=np.clip(g*n,0,n);y=np.minimum(abs(d)*n,x)
    a=np.minimum(x.astype(int),n-1);b=np.minimum(y.astype(int),a)
    u=x-a;v=y-b
    terms=[(a,b,1-np.maximum(u,v)),(a+1,b,np.maximum(0,u-v)),
           (a,np.minimum(a,b+1),np.maximum(0,v-u)),(a+1,b+1,np.minimum(u,v))]
    coeff=[(a*(a+1)//2+b,w)for a,b,w in terms]
    return lambda val:sum(val[k]*w for k,w in coeff)
def grid():
    n=96
    i,j=np.tril_indices(n+1)
    P=np.stack([1-i/n,(i+j)/(2*n),(i-j)/(2*n)],1)
    W=P@T
    likelihood=P@L
    predicted=(P[:,None,:]*L.T[None,:,:]/likelihood[:,:,None])@T
    stay=triangular(1-W[:,0],W[:,1]-W[:,2])
    ask=triangular(1-predicted[:,:,0],predicted[:,:,1]-predicted[:,:,2])
    atlas=read('grid')
    value=np.zeros(len(i))
    checked=0
    for h in range(1,97):
        free=stay(value)
        paid=(likelihood*ask(value)).reshape(len(i),9,9).sum(2)/q[None,:]-.01
        margin=paid-free[:,None]
        front=benefit*j/n-.01+np.maximum(0.,margin)@q
        value=free+np.maximum(front,0.)
        if h in (1,2,8,32,96):
            for r in atlas:
                if int(r['h'])!=h:continue
                t=int(r['i']);k=t*(t+1)//2+int(r['j'])
                calc=[-value[k],front[k],margin[k,int(r['y'])]]
                truth=[float(r[x])for x in ('value','first','late')]
                assert np.max(np.abs(np.array(calc)-truth))<tol
                checked+=1
    assert checked==len(atlas)==4095
    belief=np.array([1.,0.,0.])
    log=read('trace')
    for t,r in enumerate(log):
        g=1-belief[0];d=belief[1]-belief[2]
        f=triangular(np.array(g),np.array(d))
        assert abs(f(front)-float(r['margin']))<tol
        assert abs(g-float(r['g']))+abs(d-float(r['d']))<tol
        buy=f(front)>1e-12
        y,z=int(r['y']),int(r['z'])
        check=buy and f(margin[:,y])>1e-12
        assert buy==bool(int(r['read']))==(y>=0)
        assert check==bool(int(r['check']))==(z>=0)
        assert int(r['act'])==int(buy and ((d>=0)==(s[y]>0)))
        if check:
            belief*=L[:,9*y+z];belief/=belief.sum()
        belief=belief@T
    assert len(log)==1024
    print('grid samples',checked,'trace steps',len(log))
def nine():
    # Column-vector transition. Hypothesis 0 is unchanged. Rows 1,5 mean no link.
    # 1..4 truthful ordinary meter, 5..8 ordinary meter stuck on the old signal.
    trans=np.eye(9);trans[0,0]=15/16;trans[1:,0]=1/128
    real=np.array([0,-1,1,2,3,-1,1,2,3])
    regular=real.copy();regular[5:]=0
    channels=(np.arange(4)[:,None]==real[None,:])*1.
    def value(post,h,n):
        z=post.sum(0)
        ret=0
        for k in range(h):
            actual=channels@post
            ret+=(64-(n if k==0 else 0))*np.maximum(0.,benefit*actual.max(0)-.01*z)
            post=trans@post
        return ret.sum()
    rows=read('nine');errs=[]
    for r in rows:
        prior=np.array([float(r[k]) for k in ('old','a0','a1','a2','a3','b0','b1','b2','b3')])[:,None]
        h,j,m,n,full=(int(r[k])for k in ('h','j','meter','n','full'))
        null,link=(L[0],L[1]) if full else (pmf(p0,n),pmf(p1,n))
        posterior=prior*np.where(((real if m else regular)==j)[:,None],link,null)
        net=n*(benefit*(channels@prior)[j,0]-.01-(.025 if m else .01))+value(posterior,h,n)-value(prior,h,0)
        errs.append(abs(net-float(r['gain'])))
    assert len(errs)==2560 and max(errs)<tol
    print('nine-state offers',len(errs),'largest absolute difference',max(errs))
def additional():
    # Detailed diagnostic, not a new validation group.
    h=.75/4
    prob=np.outer(P0.ravel(),P0.ravel())
    us=U.ravel()
    joint=prob*(1+h*np.outer(us,us))
    signed=h*(us[:,None]+us[None,:])/(1+h*np.outer(us,us))
    surplus=benefit*abs(signed)-.01
    print('one receipt maximum gross',benefit*h*abs(us).max(),'two full same-slot receipts')
    opt=(np.maximum(0,surplus)*joint).sum()
    bonus=benefit*h*(P0*abs(U)).sum()
    print('chance first useful',joint[surplus>0].sum(),'gross option per remaining',opt,'two net using fixed actions within batch (1024)',1022*opt-.04)
    print('second compulsory action could save',bonus,'two full with online action',1022*opt-.04+bonus)
    # Compare one-time payment and recurring loss from the exported score files.
    data=read('strong')
    def column(who,k):
        sub=sorted((r for r in data if r['policy']==who and r['world']=='mixed'),key=lambda r:int(r['rep']))
        assert list(map(lambda r:int(r['rep']),sub))==list(range(512))
        return np.array([float(r[k]) for r in sub])
    diff=lambda k:column('choose',k)-column('gate',k)
    W=weights(512,1869101)
    full=stats(diff('loss'),W)
    first=(8*diff('loss')-diff('tail'))/7
    print('gate saving overall',full,'first 28',stats(first,W),'final 4',stats(diff('tail'),W))
    frac=diff('tail').mean()/(8*full['gain'])
    print('share in last four',frac)
    target=next(r for r in read('strong_paired')if (r['world'],r['other'],r['metric'])==('mixed','gate','loss'))
    close([full['gain'],full['low'],full['high']],[-float(target[k])for k in ('gain','high','low')])
    # Unchanged observations need to imply the same purchases even when the physical truth differs.
    partner=read('partner')
    for p in ('batch','rank'):
        def rows(w):return [r for r in partner if r['world']==w and r['policy']==p]
        print(p,'last check in late recovery after recovery',sum(int(r['last'])>=25 for r in rows('delay')))
        if p=='batch':
            assert all(u[k]==v[k] for u,v in zip(rows('delay'),rows('dead')) for k in ['early','late','first','last','deadProb','confidence'])
    ver=read('verified')
    for w in ('stable','mixed','clear','lag','both','gone','late'):
        chosen=[r for r in ver if r['world']==w and r['policy']=='choose']
        forced=[r for r in ver if r['world']==w and r['policy']=='anchor']
        assert len(chosen)==len(forced)==512
        assert all(a[k]==b[k] for a,b in zip(chosen,forced)for k in a if k!='policy')
    print('verified free meter choice exactly equals anchor-only on 3584 records')
if __name__=='__main__':
    laws();offers();grid();nine();additional();print('AUDIT PASSED')
