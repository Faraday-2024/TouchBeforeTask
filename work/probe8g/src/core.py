"""Readers and input controls use the 08F definitions."""
from shared import *
SEEDS=[11,37,83]
TASKS=['first3','last3']
PRICES=[0.,.02,.05,.10,.20]
def lin(X,Y,lam):
    mu=X.mean(0);sc=X.std(0).clip(1e-8)
    tr=(X-mu)/sc
    bias=Y.mean(0)
    if X.shape[1]>len(X):
        coef=tr.T@np.linalg.solve(tr@tr.T+lam*np.eye(len(X)),Y-bias)
    else:coef=np.linalg.solve(tr.T@tr+lam*np.eye(X.shape[1]),tr.T@(Y-bias))
    return lambda z:bias+((z-mu)/sc)@coef
def penalty(y,p):
    return (abs(y)-y*np.sign(p))*.5
def features(a,p):return np.column_stack([a,p,abs(p)])

def simple(x,mu,sd):
    h=x.reshape(len(x),-1);s=h[:192]
    z=(h-s.mean(0))/s.std(0).clip(1e-8)
    basis=np.linalg.svd(z[:192],full_matrices=False)[2]
    a=np.linalg.norm(x[:,:,:3],axis=2);b=np.linalg.norm(x[:,:,3:],axis=2)
    def moments(v):return [v.mean(1),v.std(1),v.max(1),np.sqrt(np.mean(np.diff(v)**2,1))]
    dif=np.diff((x-mu)/sd,axis=1)
    energy=np.column_stack([np.sqrt((dif**2).mean(1)),np.sqrt((dif**2).mean((1,2))),np.linalg.norm(dif,axis=2).max(1)])
    return dict(pca=z@basis[:8].T,bins=a.reshape(len(x),8,8).mean(2),stats=np.stack(moments(a)+moments(b),1),blank=np.zeros((len(x),8)),wide=z,energy=energy)

def peaks(w):
    return np.stack([np.linalg.norm(w[:,:,j:j+3],axis=-1).max(1)for j in [0,3]],1)
def gap(values,q):return values[q[:,0]]-values[q[:,1]]
def load(file):
    with np.load(file,allow_pickle=False) as z:return {k:z[k]for k in z.files}
def equal(a,b):
    if not np.allclose(a,b,rtol=1e-6,atol=2e-8,equal_nan=True):raise ValueError('mismatch '+str(np.max(abs(a-b))))
def energy(x,n=192):
    dif=np.diff((x-x[:n].mean((0,1)))/x[:n].std((0,1)).clip(1e-8),axis=1)
    return np.column_stack([np.sqrt((dif**2).mean(1)),np.sqrt((dif**2).mean((1,2))),np.linalg.norm(dif,axis=2).max(1)])
