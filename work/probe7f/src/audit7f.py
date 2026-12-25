"""Arithmetic checks, causal information isolation and cross-run parity."""
from trial7f import *
from experiment7e import interact as previous
from dual import replay,RIVALS,new_weights,PERM
from control import fixed_policy

def direct(tab):
    lib=tab.lib
    m=lib.m
    rng=np.random.default_rng(819703)
    forecasts=np.tile(m.pred,(12,1,1,1))
    # Build each individual latent state's prediction without the A,B shortcut.
    for k,r in np.ndindex(2,5):
        forecasts[2+5*k+r,k]=m.avg[:,None]*(1-LEVELS[r])+LEVELS[r]*lib.pred[k][k]
    for c,k in np.ndindex(4,2):
        like=tab.mix[c,:8,8] if k==0 else tab.mix[c,8,:8]
        marginal=like.sum(1)
        np.testing.assert_allclose(marginal,np.tile(m.pk[k,c,:,None],(1,12)),atol=1e-12)
    b=np.concatenate([np.eye(12),rng.dirichlet(np.full(12,.13),100),rng.dirichlet(np.ones(12),48)])
    mem=np.tile(np.array(list(np.ndindex(4,4))),(len(b),1))
    b=np.repeat(b,16,axis=0)
    dummy=np.zeros((len(b),6))
    A,B=weights(b,dummy,np.repeat('joint',len(b)))
    assert np.all(A+B<=1.+1e-12)
    action,choose,rev,cost=response(tab,mem,A,B)
    for z,((i,j),p) in enumerate(zip(mem,b)):
        pred=(p@forecasts.reshape(12,-1)).reshape(2,4,8)
        prices=[min(m.avg[i],m.avg[j])]
        for x,y in [(i,j),(j,i)]:
            for k in [0,1]:
                prices.append(PRICE+sum(m.pk[k,x,l]*min(pred[k,x,l],m.avg[y]) for l in range(8)))
        assert np.max(np.abs(prices-cost[z]))<1e-12
        assert prices[action[z]]<=min(prices)+1e-12
        if action[z]:
            side=int(action[z]>2)
            k=(action[z]-1)%2
            c=(i,j)[side]
            means=m.avg[[i,j]]
            select=choose[z,:8]==side
            cov=((m.pred[k,c]-m.avg[c])*select)@m.pk[k,c]
            assert rev[z]==(cov>1e-10)
            for l in range(8):
                means[side]=pred[k,c,l]
                assert means[choose[z,l]]<=means.min()+1e-12
        else:
            assert not rev[z] and choose[z,8]==(m.avg[j]<m.avg[i])
    cube=np.take_along_axis(b,PERM[b.argmax(1)],axis=1)
    np.testing.assert_array_equal(np.sort(cube),np.sort(b))
    np.testing.assert_array_equal(cube[np.arange(len(b)),b.argmax(1)],b.max(1))
    np.testing.assert_allclose(cube[:,2:].reshape(-1,2,5).sum(2),b[:,2:].reshape(-1,2,5).sum(2),atol=1e-12)
    a1,b1=new_weights(b,dummy,np.repeat('swap',len(b)))
    a2,b2=weights(cube,dummy,np.repeat('joint',len(b)))
    np.testing.assert_allclose(a1,a2,atol=1e-12)
    np.testing.assert_allclose(b1,b2,atol=1e-12)
    print(stamp(),'All bin marginals identical across explanations. Verified',len(b),'independent state-weighted action problems and permutations.',flush=True)

def sequential(tab,te,scale):
    w=World(te,tab.lib.m,scale,6,819837)
    environment(w,tab.lib.m,'r80_s')
    mem=w.obs[...,0].copy()
    data=w.read
    fb=w.feedback
    log,shadow=interact(tab,mem,data,fb)
    ref,_=previous(tab,mem,data,fb,PREV)
    np.testing.assert_array_equal(log[:,:len(PREV),:,:4],ref[...,:4])
    np.testing.assert_array_equal(log[:,:len(PREV),:,5],ref[...,4])
    print(stamp(),'All five 06/07D/07E policy control tapes are identical on',T*w.n,'steps each.',flush=True)
    joint=log[:,ARMS.index('joint')]
    assert np.any(joint[...,4]>0)
    act=joint[...,0]
    pick=joint[...,1]
    review=joint[...,2]
    masked=np.full_like(data,-87,dtype=int)
    t,j=np.nonzero(act)
    u=(act[t,j]>2).astype(int)
    k=(act[t,j]-1)%2
    masked[t,j,u,k]=data[t,j,u,k]
    t,j=np.nonzero(review>=0)
    u=pick[t,j]
    k=review[t,j]
    assert (masked[t,j,u,k]==-87).all()
    masked[t,j,u,k]=data[t,j,u,k]
    kept=np.full_like(fb,np.nan,dtype=float)
    t=np.arange(T)[:,None]
    j=np.arange(w.n)
    kept[t,j,pick]=fb[t,j,pick]
    w.y=w.label=w.state=w.aged=w.line=None
    restricted,_=interact(tab,mem,masked,kept,['joint'],shadows=False)
    np.testing.assert_array_equal(restricted[:,0],joint)
    print(stamp(),'Joint identical with shadows removed, all unbought readings poisoned, hidden labels removed, unchosen outcomes masked.',flush=True)
    dual,_=replay(tab,mem,data,fb)
    for name in ['joint','ends','three','map']:
        np.testing.assert_array_equal(dual[:,RIVALS.index(name)],log[:,ARMS.index(name),:,:5])
    print(stamp(),'Four common arms identical in both simulators.',flush=True)
    at=1215
    mem[at:]=3-mem[at:]
    data[at:]=7-data[at:]
    fb[at:]=-12.
    new,alt=interact(tab,mem[:at+64],data[:at+64],fb[:at+64])
    np.testing.assert_array_equal(log[:at],new[:at])
    np.testing.assert_array_equal(shadow[:at],alt[:at])
    print(stamp(),'All policy and shadow decisions before a changed suffix reproduced.',flush=True)

def main():
    lib,_,te,scale=load()
    tab=Tables(lib)
    direct(tab)
    sequential(tab,te,scale)
if __name__=='__main__':execute('audit',main)
