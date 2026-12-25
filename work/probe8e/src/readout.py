"""After freezing all 450 codes. Construct withheld outcomes, then calibrate strictly forward."""
from shared import *
from collections import defaultdict
NAMES=['level','variation','spread','effort']
SIMPLE=['stats','total','blank','carry']
KEYS=[(m,sd)for m in MODELS for sd in SEEDS]+[(m,0)for m in SIMPLE]
def sensors():
    raw=load()
    def signals(start):
        x=raw[:,start:start+64]
        p=x.sum(2,dtype=np.float64)
        ss=np.einsum('btc,btc->bt',x,x,dtype=np.float64)
        assert ss.min()>0
        return p,p**2/ss
    def dif(p):return np.sqrt((np.diff(p,axis=1)**2).mean(1))
    def channels(x):return [x.mean(1),x.std(1),x.max(1),dif(x)]
    p,q=signals(16)
    a,b=signals(80)
    with np.load('data/real.npz')as data:
        j=np.stack([data['joint'+str(i)][80:,2] for i in range(300)]).astype('d')
    e=np.sqrt(j.var(1).mean(1))
    target=np.stack([a.mean(1),a.std(1),b.mean(1),e],axis=1)
    carry=np.stack([p.mean(1),p.std(1),q.mean(1),np.full(300,np.nan)],1)
    z={'stats':np.stack(channels(p)+channels(q),axis=1),
       'total':np.stack([*channels(p),p.min(1),*np.quantile(p,[.1,.9],axis=1),p[:,-1]],1),
       'blank':np.zeros((300,8))}
    return target,carry,z,a.reshape(300,8,8).mean(2)
def predict(x,y,s,q):
    m=x[s].mean(0);sd=x[s].std(0).clip(1e-8)
    tr=(x[s]-m)/sd
    mu=y[s].mean(0)
    v=np.linalg.solve(tr.T@tr+np.eye(8),tr.T@(y[s]-mu))
    return mu+(x[q]-m)/sd@v
def scales(y):
    u=np.var(y[4:],axis=0)
    assert u.min()>0
    return u
def calibrated(p,y):
    # The only feedback provided to the reader is y[:4]. No smoothing across blocks.
    assert y.shape==(4,4)
    a=p[:4].mean(0);b=y.mean(0)
    v=p[:4]-a
    h=(v*(y-b)).sum(0)
    d=np.square(v).sum(0)
    w=np.clip(np.divide(h,d,out=np.zeros_like(d),where=d>1e-16),0,1)
    return {'raw':(p[4:],np.ones(4)),'bias1':(y[0]+p[4:]-p[0],np.ones(4)),
            'bias4':(b+p[4:]-a,np.ones(4)),'trust4':(b+w*(p[4:]-a),w)}
def main():
    _,a,y,t=meta()
    with np.load('results/codes.npz',allow_pickle=False)as data:codes={k:data[k].astype('d')for k in data}
    with np.load('results/heads.npz',allow_pickle=False)as data:heads={k:data[k].astype('d')for k in data}
    assert len(codes)==450 and len(heads)==270
    target,carry,controls,later=sensors()
    full=[];orig=[];frozen=[];idx=[];rawdirect=[]
    for g,s,q in groups(a,y,t):
        f=g['fold']
        assert len(q)==30 and not set(q)&set(s)
        idx.append(q)
        zt=target[q]
        norm=scales(zt)
        base=carry[q,0,None]
        direct=(later[q][4:]-base[4:])**2
        orig.append(dict(**g,method='carry',seed=0,mse=direct.mean(),ratio=1.,mae=np.sqrt(direct).mean()))
        hr=[]
        for method in FORECAST:
            for sd in SEEDS:
                h=heads[datakey(f,method,sd)][q]
                if method in ['residual','res_shuf','spatial']:h=h+base
                err=h[4:]-later[q][4:]
                cost=np.square(err).mean()
                orig.append(dict(**g,method=method,seed=sd,mse=cost,ratio=cost/direct.mean(),mae=abs(err).mean()))
                hr.append(h)
        rawdirect.append(hr)
        hh=[]
        for method,sd in KEYS:
            if method=='carry':p=carry[q]
            else:
                x=controls[method] if sd==0 else codes[datakey(f,method,sd)]
                assert x.shape==(300,8)
                p=predict(x,target,s,q)
            hh.append(p)
            for rule,(pred,w)in calibrated(p,zt[:4]).items():
                delta=pred-zt[4:]
                mse=(delta**2).mean(0)
                mae=abs(delta).mean(0)
                for i,name in enumerate(NAMES):
                    if i==3 and method=='carry':continue
                    assert np.isfinite(mse[i]) and 0<=w[i]<=1
                    full.append(dict(**g,method=method,seed=sd,task=name,rule=rule,mse=mse[i],mae=mae[i],norm=mse[i]/norm[i],weight=w[i]))
        frozen.append(hh)
    assert len(full)==16200 and len(orig)==570
    write('results/detail.csv',full);write('results/direct.csv',orig)
    np.savez_compressed('results/readouts.npz',raw=frozen,index=idx,targets=target,early=carry,segments=later,heads=rawdirect)
    print(len(full),len(orig),'rows verified')
if __name__=='__main__':main()
