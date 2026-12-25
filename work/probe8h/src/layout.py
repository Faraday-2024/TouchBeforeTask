"""No reference to candidate labels, control metadata, or texture identifiers."""
from pathlib import Path
import numpy as np,csv
SEEDS=[11,37,83]
MODES=['cross','cross_break','rank','future','future_shuffle','recon','latent','choice','choice_shuffle','random']
BATCH=64;STEPS=200
def split(packed):
    x=packed['x'];fold=packed['fold'];strict=packed['strict']
    assert x.shape[1:]==(2,2,2,4096,3) and x.dtype==np.float32
    assert len(x)==len(fold)==len(strict)and set(np.unique(fold))==set(range(5))
    for cohort,include in [('strict',strict),('full',np.ones(len(x),bool))]:
        for k in range(5):
            src=np.flatnonzero(include&(fold!=k));dst=np.flatnonzero(include&(fold==k))
            if min(len(src),len(dst))<2:
                print('INVALID fold',cohort,k,'training',len(src),'held',len(dst))
                continue
            visible=x[np.r_[src,dst],:,:,0].reshape(-1,4096,3)
            feedback=x[src,:,:,1].reshape(-1,4096,3)
            yield cohort,k,src,dst,visible,feedback
def schedule(n,seed,steps=STEPS):
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,n*4,(steps,BATCH))
    d=np.arange(n*4);tex=d//4;act=(d//2)%2;rep=d%2
    arr=rng.permutation(n)
    s=np.empty(n,dtype=int);s[arr]=np.roll(arr,1)
    swap=np.where(act==0,s[tex],np.argsort(s)[tex])
    whole=swap*4+act*2+rep
    pair=swap*4+(1-act)*2+rep
    assert np.array_equal(pair[pair],d)and np.all(whole//4!=tex)and np.all(whole%4==d%4)
    return draws,whole,pair
def labels(y):
    # Source sweeps only, float64 in their recorded units before any standardization.
    assert len(y)%4==0 and y.shape[1:]==(4096,3)
    own=np.sqrt(np.mean(np.diff(y.astype('d'),axis=1)**2,axis=(1,2)))
    avg=own.reshape(-1,2,2).mean(2)
    other=np.repeat(avg[:,::-1],2,axis=1).ravel()
    delta=np.repeat((avg[:,1]-avg[:,0]),4)
    return own,other,delta
def simple(x):
    h=x.astype('d')
    diff=np.diff(h,axis=1);vec=np.linalg.norm(diff,axis=2)
    energy=np.c_[np.sqrt(np.mean(diff**2,axis=1)),h.std(1),np.sqrt(np.mean(vec**2,axis=1)),vec.max(1)]
    spectrum=(abs(np.fft.rfft(h-h.mean(1,keepdims=True),axis=1,norm='ortho'))**2).sum(2)
    bins=[1,17,33,65,129,257,513,1025,2049]
    bands=np.stack([np.log1p(spectrum[:,a:b].sum(1))for a,b in zip(bins,bins[1:])],1)
    assert energy.shape==bands.shape==(len(x),8)
    return dict(energy=energy,bands=bands,blank=np.zeros_like(bands))
def save(path,rows):
    with open(path,'x',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
def test():
    rng=np.random.default_rng(222)
    z=rng.standard_normal((15,2,2,2,4096,3),dtype='f')
    data=dict(x=z,fold=np.arange(15)%5,strict=np.arange(15)<12)
    records=list(split(data))
    assert len(records)==10
    for cohort,k,i,j,u,y in records:
        assert np.array_equal(u[::4],z[np.r_[i,j],0,0,0])
        assert np.array_equal(y[3::4],z[i,1,1,1])
        a,b,d=labels(y)
        assert np.allclose(a.reshape(-1,2,2).mean(2)[:,1],b[0::4])
        assert np.allclose(a.reshape(-1,2,2).mean(2)[:,0],b[3::4])
        assert np.allclose(d[0::4],b[0::4]-b[3::4])
        for seed in SEEDS:
            _,s,p=schedule(len(i),seed)
            assert np.array_equal(b[s],np.repeat(a.reshape(-1,2,2).mean(2),2,axis=1).ravel()[p])
    base=simple(z[0,0,0,0][None]);assert all(np.isfinite(t).all()for t in base.values())
    print('PASS synthetic 10 split layouts, all paired shuffles, independent directions and repeats, two eight-number controls')
if __name__=='__main__':test()
