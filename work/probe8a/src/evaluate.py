"""Frozen transfer probes, no network selection with held outcomes."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import numpy as np
import csv,hashlib
from pathlib import Path
N=2560
seeds=[83,149,271]
tasks=['slip','indent','rebound']
def write(name,data):
    with open('results/'+name+'.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(name,len(data),flush=True)
def standard(a):
    return (a-a[:N].mean(0))/np.maximum(a[:N].std(0),1.e-12)
def features(X):
    # train-only normalization. Retain ordering for PCA and a transparent 8-number summary.
    X=X.astype(float)
    A=X-X[:N].mean((0,1))
    A/=X[:N].std((0,1))
    flat=A.reshape(len(X),-1);flat-=flat[:N].mean(0)
    _,eig=np.linalg.eigh(flat[:N].T@flat[:N]/N)
    summary=np.column_stack([X[:,45:60,1].mean(1),X[:,85:135,0].mean(1),X[:,85:135,1].mean(1),
                    X[:,:,0].max(1),X[:,:,1].min(1),X[:,-10:,2].mean(1),X[:,-10:,3].mean(1),X[:,:,3].min(1)])
    return dict(raw=flat,pca8=flat@eig[:,-8:],summary8=summary,blank=flat[:,:1]*0,commands=flat.reshape(len(X),160,6)[:,:,4:].reshape(len(X),-1))
def predict(X,y,n,corrupt=None):
    # Standardize codes without task labels. Ridge on the first n demonstrations only.
    mean=X[:N].mean(0);s=np.maximum(X[:N].std(0),1.e-12)
    X=(X-mean)/s
    if corrupt is not None:X[N+512:]=(corrupt[N+512:]-mean)/s
    x=X[:n];xc=x-x.mean(0);z=X[N:]-x.mean(0)
    yc=y[:n]-y[:n].mean(0)
    if n<xc.shape[1]:
        l,v=np.linalg.eigh(xc@xc.T/n);a=z@xc.T@v/n;b=v.T@yc
    else:
        l,v=np.linalg.eigh(xc.T@xc/n);a=z@v;b=v.T@xc.T@yc/n
    alphas=10.**np.arange(-6,3)
    arr=np.stack([a@(b/(np.maximum(0,l[:,None])+q))+y[:n].mean(0)for q in alphas])
    val=((arr[:,:512]-y[N:N+512])**2).mean(1)
    best=val.argmin(0)
    return {'tuned':(arr[best,512:,np.arange(3)].T,alphas[best]),'fixed':(arr[4,512:],np.repeat(.01,3))}
def run():
    import sys
    print(sys.version,np.__version__)
    zfile=Path('results/codes.npz')
    assert zfile.exists() and Path('results/frozen.sha256').exists()
    sha=hashlib.sha256(zfile.read_bytes()).hexdigest()
    assert sha in Path('results/frozen.sha256').read_text()
    with np.load(zfile)as f:codes={k:f[k].astype(float)for k in f}
    with np.load('results/ablations.npz')as f:abl={k:f[k].astype(float)for k in f}
    with np.load('data/experience.npz')as f:baseline=features(f['x'])
    # All embeddings fixed before opening the evaluation file.
    with np.load('data/held.npz')as f:
        meta=f['meta'];y=f['w']
    assert np.array_equal(meta[:,0],np.repeat(np.arange(4),[N,512,640,640]))
    assert np.unique(meta[:,1:],axis=0).shape[0]==len(y)
    assert ((meta[-640:,1]<.2)|(meta[-640:,1]>.96)).all() and ((meta[-640:,2]<450)|(meta[-640:,2]>1800)).all()
    scale=y[:N].std(0);assert np.all(scale>1e-7)
    print('target SDs',scale,flush=True)
    Z=standard(y)
    sets={k:[(0,a,None)]for k,a in baseline.items()}
    dim=[]
    for k,a in codes.items():
        name,seed=k.rsplit('_',1)
        sets.setdefault(name,[]).append((int(seed),a,None))
        sv=np.linalg.svd(a[:N]-a[:N].mean(0),compute_uv=False)**2;w=sv/sv.sum()
        dim.append(dict(method=name,seed=seed,effectiveRank=np.exp(-w@np.log(np.maximum(w,1e-20))),firstPC=w[0]))
        for ext in ('nf','np'):
            sets.setdefault(name+'_'+ext,[]).append((int(seed),a,abl[k+'_'+ext]))
    write('dimensions',dim)
    pairs={};raw=[];reg={};per=[]
    for j,w in enumerate(['in','out']):
        ix=np.random.default_rng(831712+j).permutation(640).reshape(320,2)+j*640
        pairs[w]=ix
        raw.extend(dict(split=w,pair=i,left=l+N+512,right=r+N+512)for i,(l,r) in enumerate(ix))
    write('pairs',raw)
    for name,items in sets.items():
        for seed,x,corrupt in items:
            for n in ([64]if corrupt is not None else [16,64,256,N]):
                for setting,(pred,alpha) in predict(x,Z,n,corrupt).items():
                    for w,(l,r) in ((w,ix.T)for w,ix in pairs.items()):
                        truth=Z[N+512:][l]-Z[N+512:][r];score=pred[l]-pred[r]
                        margin=np.sign(truth)*np.sign(score)
                        loss=np.abs(truth)*(.5-.5*margin)
                        denom=np.abs(truth)*.5
                        key=(setting,n,w,name)
                        reg.setdefault(key,[]).append(loss)
                        x0=dict(setting=setting,n=n,split=w,method=name,seed=seed,skill=1-loss.mean()/denom.mean())
                        for k,t in enumerate(tasks):
                            x0.update({t:1-loss[:,k].mean()/denom[:,k].mean(),t+'Regret':loss[:,k].mean()*scale[k],t+'Alpha':alpha[k]})
                        per.append(x0)
    write('per_seed',per)
    store={k:np.mean(v,axis=0)for k,v in reg.items()}
    np.savez('results/losses.npz',**{'__'.join(map(str,k)):v for k,v in store.items()})
    summary=[];diff=[]
    for (setting,n,w,name),loss in store.items():
        blank=store[setting,n,w,'blank']
        seed_scores=[1-l.mean()/blank.mean()for l in reg[setting,n,w,name]]
        row=dict(setting=setting,n=n,split=w,method=name,skill=1-loss.mean()/blank.mean(),regret=loss.mean(),
            seedMin=min(seed_scores),seedMax=max(seed_scores))
        for k,t in enumerate(tasks):
            row[t]=1-loss[:,k].mean()/blank[:,k].mean()
            row[t+'Regret']=scale[k]*loss[:,k].mean()
        summary.append(row)
    write('summary',summary)
    for j,w in enumerate(['in','out']):
        mat=np.random.default_rng(831900+j).multinomial(320,np.ones(320)/320,10000)/320
        for setting in ('tuned','fixed'):
            blank=store[setting,64,w,'blank'].mean(1)
            den=mat@blank
            for base in ('rank','feedback','future','latent','reconstruct'):
                for other in sets:
                    if base==other or ('_'in other and not other.startswith(base+'_')):continue
                    delta=(store[setting,64,w,other]-store[setting,64,w,base]).mean(1)
                    lo,hi=np.quantile((mat@delta)/den,[.025,.975])
                    diff.append(dict(setting=setting,split=w,base=base,other=other,delta=delta.mean()/blank.mean(),low=lo,high=hi))
    write('paired',diff)
    for row in summary:
        if row['setting']=='tuned' and row['n']==64 and '_' not in row['method']:
            print(row['split'],row['method'],*(round(row[k],4)for k in ['skill','slip','indent','rebound','seedMin','seedMax']))
if __name__=='__main__':run()
