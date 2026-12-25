"""Fixed-probe delayed decisions. No test outcome enters an encoder."""
import csv
import sys
from pathlib import Path
import numpy as np

TASKS = ['slip','drag','press']
FAMILIES = {'shared':(0,1),'independent':(0,2)}
BUDGETS = (2,4,8,16)
NREP = 32

def save(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def data(path):
    table=np.loadtxt(path/'physics.csv',delimiter=',',skiprows=1)
    h=np.load(path/'probe_history.npy')[:,:,:2].astype(float)
    h[:,:,1]*=-1
    a,b=(table[:,0]==0),(table[:,0]==1)
    assert not set(table[a,3])&set(table[b,3]) and not set(table[a,4])&set(table[b,4])
    return h[a],-table[a,8:],h[b],-table[b,8:]

def observe(h,seed,noise=1.):
    rng=np.random.default_rng(seed)
    g=rng.normal(size=(len(h),1,2))
    o=rng.normal(size=(len(h),1,2))
    x=h*(1+noise*.02*g)+noise*(.06*o+.05*rng.normal(size=h.shape))
    slide=x[:,210:265].mean(1)
    proxies=np.column_stack((slide[:,0]/np.maximum(.1,slide[:,1]),-x[:,115:145,1].mean(1)))
    raw=x.reshape(len(h),12,25,2).mean(2).reshape(len(h),24)
    return proxies,raw

def sample(h,n,seed,noise=1.):
    return tuple(np.concatenate(z) for z in zip(*(observe(h,i,noise) for i in range(seed,seed+n))))

def ranks(x,ref):
    return np.column_stack([np.searchsorted(np.sort(v),u,side='right')/len(ref)
                            for u,v in zip(x.T,ref.T)])

def quant(x,b):
    return np.minimum(np.floor(x*(1<<b)).astype(int),(1<<b)-1)

def allocation(r,b,m):
    a=quant(r[:,0],m)
    c=quant(r[:,1],b-m)
    code=(a<<(b-m))|c
    assert code.max()<2**b
    # Read only the stored integer. The third utility increases with compliance.
    f=code>>(b-m)
    k=code&((1<<(b-m))-1)
    return np.stack([f,-f,k],axis=1)

def nearest(x,c):
    d=(x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*(x@c.T)
    lab=d.argmin(1)
    return lab,d[np.arange(len(x)),lab]

def kmeans(x,k,seed):
    rng=np.random.default_rng(seed)
    best=np.inf
    for rep in range(3):
        # k-means++ initialization and Lloyd iterations. Preserve empty centres.
        c=[x[rng.integers(len(x))]]
        ds=np.full(len(x),np.inf)
        for _ in range(1,k):
            ds=np.minimum(ds,((x-c[-1])**2).sum(1))
            c.append(x[rng.choice(len(x),p=ds/ds.sum())])
        c=np.asarray(c)
        for _ in range(35):
            lab,dist=nearest(x,c)
            count=np.bincount(lab,minlength=k)
            new=np.stack([np.bincount(lab,weights=v,minlength=k) for v in x.T],1)
            mask=count>0
            new[mask]/=count[mask,None]
            new[~mask]=c[~mask]
            if np.array_equal(new,c):
                break
            c=new
        lab,dist=nearest(x,c)
        if dist.sum()<best:
            best=dist.sum()
            result=c.copy(),lab.copy()
    return result

def vq(train,test,y,b,seed):
    mean=train.mean(0)
    scale=np.maximum(train.std(0),1e-8)
    c,lab=kmeans((train-mean)/scale,2**b,seed)
    # Only train labels provide the readout per code.
    lookup=np.zeros((len(c),3))
    for i in np.unique(lab):
        lookup[i]=y[lab==i].mean(0)
    idx=nearest((test-mean)/scale,c)[0]
    assert idx.max()<2**b
    return lookup[idx]

class Scores:
    def __init__(self,y):
        self.i,self.j=np.triu_indices(len(y),1)
        self.d=(y[self.i]-y[self.j]).T.copy()
        self.den=np.abs(self.d).sum(1)

    def all(self,p):
        delta=(p[self.i]-p[self.j]).T
        signed=np.sign(delta)*self.d
        gain=signed.sum(1)/self.den
        regret=(self.den-signed.sum(1))/(2*len(self.i))
        return np.stack([gain*100,regret,100*(delta==0).mean(1),100*(signed<0).mean(1)],1)

def row_scores(s,pred,part,methods,b):
    rows=[]
    for name,x in methods.items():
        x=x.reshape(-1,len(pred),3)
        for r,z in enumerate(x):
            res=s.all(z)
            for t in FAMILIES[part]:
                score,loss,tie,wrong=res[t]
                rows.append(dict(family=part,bits=b,method=name,rep=r,task=TASKS[t],
                                 gain=score,regret=loss,tie_pct=tie,wrong_pct=wrong))
    return rows

def mean_gain(s,p,n,tasks):
    return np.mean([s.all(z)[list(tasks),0] for z in p.reshape(-1,n,3)])

def fit(path):
    tr,y,te,yt=data(path)
    train,x=sample(tr,16,100)
    val,_=sample(tr,8,200)
    test,xt=sample(te,NREP,300)
    vt=ranks(val,train)
    rt=ranks(test,train)
    rt_train=ranks(train,train)
    ylab=np.tile(y,(16,1))
    scorer=Scores(yt)
    vs=Scores(y)
    rows,summary,plan,contrasts=[],[],[],[]
    for b in BUDGETS:
        methods={'friction':allocation(rt,b,b),'equal':allocation(rt,b,b//2),
                 'continuous':test[:,[0,0,1]]*[1,-1,1]}
        if b<=8:
            methods['raw_vq']=vq(x,xt,ylab,b,700+b)
            methods['joint_vq']=vq(rt_train,rt,ylab,b,800+b)
        contrast={}
        for fam,tasks in FAMILIES.items():
            vals=[]
            for m in range(b+1):
                score=mean_gain(vs,allocation(vt,b,m),len(y),tasks)
                vals.append(score)
                plan.append(dict(family=fam,bits=b,friction_bits=m,compliance_bits=b-m,validation=score))
            m=int(np.argmax(vals))
            candidates=dict(methods)
            candidates['selected']=allocation(rt,b,m)
            # Two different writes only in this early-cue comparator.
            early=allocation(rt,b,b)
            early[:,2]=allocation(rt,b,0)[:,2]
            candidates['early']=early
            if b<=8:
                candidates['family_vq']=methods['friction'] if fam=='shared' else methods['joint_vq']
            rr=row_scores(scorer,yt,fam,candidates,b)
            rows+=rr
            gs={}
            for name in candidates:
                vv=np.asarray([z['gain'] for z in rr if z['method']==name]).reshape(NREP,2)
                g=vv.mean(1)
                gs[name]=g
                summary.append(dict(family=fam,bits=b,method=name,avg_gain=g.mean(),
                                    q05=np.quantile(g,.05),q95=np.quantile(g,.95),
                                    slip=vv[:,0].mean(),other=vv[:,1].mean(),m=m if name=='selected' else ''))
            contrast[fam]=gs
        for r in range(NREP):
            a,z=contrast['shared'],contrast['independent']
            sh=a['equal'][r]-a['friction'][r]
            ind=z['equal'][r]-z['friction'][r]
            contrasts.append(dict(bits=b,rep=r,shared=sh,independent=ind,difference=ind-sh,
                early_minus_selected_shared=a['early'][r]-a['selected'][r],
                early_minus_selected_ind=z['early'][r]-z['selected'][r],
                equal_minus_joint_ind=z['equal'][r]-z['joint_vq'][r] if b<=8 else ''))
        print('bits',b,'complete',flush=True)
    for name,table in [('scores',rows),('summary',summary),('allocations',plan),('contrasts',contrasts)]:
        save(path/(name+'.csv'),table)

def binary(y,p,prior=.5):
    """Sharp bound. Independent draws with replacement, any deterministic binary map."""
    assert np.isclose(p.sum(),1)
    d=np.array([p@np.abs(v[:,None]-v[None,:])@p for v in y.T])
    z=(y-p@y)/d
    h=z*np.array([prior,1-prior])
    trial=[p@np.abs(h[:,0]+s*h[:,1]) for s in (-1,1)]
    early=p@np.abs(h).sum(1)
    return 100*max(trial),100*early,(-1,1)[np.argmax(trial)]

def bounds(path):
    _,_,_,yt=data(path)
    n=int(np.sqrt(len(yt)))
    out=[]
    for diagonal in ('aligned','reversed'):
        diag=np.eye(n)/n
        if diagonal=='reversed':
            diag=diag[:,::-1]
        for mix in (0,.25,.5,.75,.9,1):
            p=((1-mix)/n**2+mix*diag).ravel()
            for fam,tasks in FAMILIES.items():
                for prior in (.1,.25,.5,.75,.9):
                    late,early,s=binary(yt[:,tasks],p,prior)
                    out.append(dict(family=fam,alignment=diagonal,mix=mix,slip_prior=prior,
                                    late=late,early=early,gap=early-late,direction=s))
    save(path/'binary.csv',out)

if __name__=='__main__':
    folder=Path(sys.argv[1])
    bounds(folder)
    fit(folder)
