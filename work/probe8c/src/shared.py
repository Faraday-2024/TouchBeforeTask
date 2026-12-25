"""Array protocol; costs and all action meanings fixed before opening target outcomes."""
import numpy as np,csv,hashlib
from pathlib import Path
N,L,S,T=2560,4096,5120,7168
B=T-S
price=np.array([.01,.02,.04,.08,.16])
count=np.array([0,1,1,1,1,1,1,2])
perm=[1,0,3,2,5,4,6]
ablate=['paths','noCmd','permute','forecast']
def load(chunk):
    out={}
    for prefix in ['','basic_']:
        with np.load('results/'+prefix+chunk+'.npz')as f:
            for k in f.files:out[k]=f[k].astype('d')
    return out
def directions():
    x=np.load('data/first.npy',mmap_mode='r')[:,:,:,4:]
    c=(x[:,:,[19,39,79,99,119,134,149,159]]/[.0034,.0036]).reshape(T,2,16)
    amp=np.max(abs(x[:,:,:,0]),axis=2)/.0034
    return c,amp
def fit(raw,demo):
    m=raw[:N].mean(0);sd=raw[:N].std(0).clip(1e-12)
    a=(raw-m)/sd
    tr=a[:64];x=tr-tr.mean(0)
    y=(demo-demo.mean(0))/demo.std(0)
    beta=x.T@np.linalg.solve(x@x.T+.64*np.eye(64),y)
    return a[N:].reshape(T,2,-1),beta,tr.mean(0),m,sd
def posterior(z,cmd,beta,center,mode='full'):
    # n x tasks x features. Second view swaps sides to enforce left-right symmetry.
    n=len(z);d=beta.shape[1]
    pred=(z-center)@beta
    both=[]
    for sign in [1,-1]:
        h=z[:,::sign];c=cmd[:,::sign];v=pred[:,::sign]
        sides=np.concatenate([h,c],axis=2)
        if mode in ['paths','forecast']:sides[:,:,:8]=0
        if mode in ['noCmd','forecast']:sides[:,:,8:]=0
        x=np.broadcast_to(sides.reshape(n,1,-1),(n,d,48))
        out=np.stack([v[:,0],v[:,1],abs(v[:,0]-v[:,1])],axis=2)
        if mode=='paths':out[:]=0
        both.append(np.concatenate([x,np.broadcast_to(beta.T,(n,d,8)),out],axis=2).astype('f'))
    return np.stack(both),abs(pred[:,0]-pred[:,1])
def decisions(z,more,beta,center):
    a,b=np.moveaxis((z-center)@beta,1,0)
    p,q=np.moveaxis((more-center)@beta,1,0)
    return np.stack([a-b,.5*(p[:,0]+a)-b,a-.5*(q[:,0]+b),
        p[:,1]-b,a-q[:,1],p[:,2]-b,a-q[:,2],p[:,2]-q[:,2]],axis=2)
def losses(d,actual,demo):
    v=(actual[:,0]-actual[:,1])/demo.std(0)
    return .5*(1-np.sign(d)*np.sign(v[:,:,None]))*abs(v[:,:,None])
def select(gains,scale,cost):
    return np.concatenate([np.zeros((*gains.shape[:-1],1)),gains*scale-cost*count[1:]],axis=-1).argmax(-1)
def simple(gap,amp,threshold,limit=None):
    ask=gap<threshold
    if limit is None:return np.where(ask,7,0)
    weak=amp<limit
    option=np.array([0,5,6,7])[weak[:,0]+2*weak[:,1]]
    return np.where(ask,option[:,None],0)
def pulled(a,index):return np.take_along_axis(a,index[...,None],axis=-1)[...,0]
def net(p,x):
    h=(x-p['mu'])/p['std']
    h=np.clip(h,-8,8)
    for j in range(3):
        h=h@p['w'+str(j)]+p['b'+str(j)]
        if j!=2:h=h/(1+np.exp(-np.clip(h,-50,50)))
    return .5*(h[0]+h[1][...,perm])
def rows(name,table):
    with open('results/'+name+'.csv','x',newline='')as f:
        c=csv.DictWriter(f,fieldnames=list(table[0]));c.writeheader();c.writerows(table)
def policy_list(keys):
    return [(k,m)for k in sorted(keys)for m in (['full']+ablate if k.startswith('future_')else ['full'])]
def verify(f):
    for row in Path(f).read_text().splitlines():
        h,n=row.split()
        assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==h,n
