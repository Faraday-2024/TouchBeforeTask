"""Transfer between distinct operations with real robot sequences. No simulation-to-real claim."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,zipfile,hashlib,collections
from pathlib import Path
from evaluate import write
SEEDS=(861,912,1034,1221,1904)
def groups():
    f=Path('data/robot_original.zip')
    if not f.is_file():
        import urllib.request
        urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/138/robot+execution+failures.zip',str(f))
    assert hashlib.sha256(f.read_bytes()).hexdigest()=='cdfbe0b260f4a21c5249fe0da4b1baf4041959663a9182253885ee1f41a4568e'
    data={};overlap=[];v={}
    with zipfile.ZipFile(f) as z:
        for j in range(1,6):
            lines=[x.strip()for x in z.read(f'lp{j}.data').decode('ascii').splitlines() if x.strip()]
            assert len(lines)%16==0
            d={};amb=0
            for i in range(0,len(lines),16):
                x=tuple(int(t) for line in lines[i+1:i+16] for t in line.split())
                assert len(x)==90
                if x in d and d[x]!=lines[i]:amb+=1
                d.setdefault(x,lines[i])
            v[j]=set(d)
            label,y=np.unique(list(d.values()),return_inverse=True)
            data[j]=(np.arcsinh(np.array(list(d),float)),y)
            print('LP',j,len(lines)//16,len(d),'conflicts',amb,dict(zip(label,np.bincount(y))))
    for j in v:
        for k in v:overlap.append(dict(first=j,second=k,uniqueCommon=len(v[j]&v[k])))
    assert v[2]==v[3] and v[4].issubset(v[5])
    write('overlap',overlap)
    return data,v
def norm(train,test):
    u=train.mean(0);s=train.std(0).clip(.05)
    return (train-u)/s,(test-u)/s
def encode(x,target,xx,seed,frozen=False):
    # Batch Adam and squared error. Only the training operation labels enter supervised heads.
    rng=np.random.default_rng(seed)
    p=[rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],48)),np.zeros(48),
       rng.normal(0,1/np.sqrt(48),(48,8)),np.zeros(8),
       rng.normal(0,1/np.sqrt(8),(8,target.shape[1])),np.zeros(target.shape[1])]
    m=[np.zeros_like(r) for r in p];v=[np.zeros_like(r) for r in p]
    for step in range(1,1 if frozen else 321):
        a=np.tanh(x@p[0]+p[1]);z=a@p[2]+p[3]
        e=(z@p[4]+p[5]-target)/len(x)
        dz=e@p[4].T;da=(dz@p[2].T)*(1-a*a)
        ds=[x.T@da,da.sum(0),a.T@dz,dz.sum(0),z.T@e,e.sum(0)]
        for j,g in enumerate(ds):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            p[j]-=.003*(m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1.e-8)+.001*p[j])
    def code(z):return np.tanh(z@p[0]+p[1])@p[2]+p[3]
    return norm(code(x),code(xx))[1]
def score(z,y,train,test):
    u=z[train].mean(0);X=z[train]-u
    labels=np.eye(y.max()+1)[y[train]]
    w=np.linalg.solve(X.T@X+.10*len(train)*np.eye(X.shape[1]),X.T@(labels-labels.mean(0)))
    h=((z[test]-u)@w).argmax(1)
    return np.mean([np.mean(h[y[test]==c]==c) for c in np.unique(y)])
def main():
    data,v=groups()
    rows=[];summary=[];emb={}
    for t in [1,2,3,4]:
        others=[j for j in [1,2,4]if not v[j]&v[t]]
        assert len(others)==2 and not any(v[j]&v[t]for j in others)
        x=np.vstack([data[j][0]for j in others])
        test,y=data[t]
        X,T=norm(x[:,:48],test[:,:48]);F=norm(x[:,48:],x[:,48:])[0]
        src=np.concatenate([data[j][1]+i*8 for i,j in enumerate(others)])
        labels=np.eye(16)[src];labels=norm(labels,labels)[0]
        n=min(5,np.bincount(y).min()-1)
        assert n>=1
        rng=np.random.default_rng(9800+t)
        splits=[]
        for k in range(200):
            tr=np.hstack([rng.choice(np.where(y==j)[0],size=n,replace=False) for j in np.unique(y)])
            splits.append((tr,np.setdiff1d(np.arange(len(y)),tr)))
        _,_,r=np.linalg.svd(X,full_matrices=False)
        methods={'raw':[T],'pca8':[norm(X@r[:8].T,T@r[:8].T)[1]]}
        for seed in SEEDS:
            rng=np.random.default_rng(seed+70)
            mixed=np.vstack([rng.permutation(part)for part in np.split(F,[len(data[others[0]][1])])])
            for name,response in [('random',X),('reconstruct',X),('future',F),('mixedup',mixed),('diagnosis',labels)]:
                methods.setdefault(name,[]).append(encode(X,response,T,seed,name=='random'))
        for method,features in methods.items():
            scores=[]
            for idx,z in enumerate(features):
                emb[f'lp{t}_{method}_{idx}']=z
                scores.append([score(z,y,*pair)for pair in splits])
            av=np.array(scores).mean(axis=0)
            for k,s in enumerate(av):rows.append(dict(target=t,method=method,split=k,balanced=s))
            means=np.array(scores).mean(1)
            summary.append(dict(target=t,sources='+'.join(map(str,others)),n=len(y),labelsEach=n,method=method,balanced=av.mean(),seedLo=means.min(),seedHi=means.max()))
        print(t,'source',others,'shots',n,' '.join(r['method']+' %.4f'%r['balanced']for r in summary[-7:]),flush=True)
    write('real',rows);write('real_summary',summary)
    np.savez('results/real_codes.npz',**emb)
if __name__=='__main__':main()
