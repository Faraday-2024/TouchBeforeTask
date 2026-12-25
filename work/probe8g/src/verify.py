"""Independent ID reconstruction, SVD, cost controls and variance decomposition. No call to training or scoring programs."""
import numpy as np,csv,hashlib,itertools
from pathlib import Path
def read(f):
    with open(f,encoding='utf8')as h:return list(csv.DictReader(h))
def load(f):
    with np.load(f) as z:return {k:z[k].astype(float)for k in z.files}
def eq(a,b,tag=''):
    if not np.allclose(a,b,atol=2e-8,rtol=2e-6,equal_nan=True):raise ValueError(str(tag)+' '+str(np.max(abs(a-b))))
def ridge(x,y,q,lam):
    shift=x.mean(0);s=x.std(0).clip(1e-8)
    u,d,v=np.linalg.svd((x-shift)/s,full_matrices=False)
    return ((q-shift)/s)@v.T@((d/(lam+d*d))[:,None]*(u.T@(y-y.mean(0))))+y.mean(0)
def penalty(y,p):return abs(y)*((y*p<0).astype(float)+.5*(p==0))
meta=read('data/trials.csv')
surfaces=sorted({r['surface']for r in meta})
keys=sorted({int(r['mass'])for r in meta})
idx={(r['surface'],int(r['mass']),r['dyn'],r['action']):int(r['id'])for r in meta}
raw=load('data/real.npz')['wrench']
pks=np.stack([np.sqrt(np.sum(raw[:,:,j:j+3]**2,axis=2)).max(1)for j in (0,3)],1)
old=load('data/codes.npz');old.update(load('data/ctrl_codes.npz'))
def group(h):
    u=int(h['first']);a=[h['probe0'],h['probe1']]
    b=[h['option0'],h['option1']]
    assert len(set(a+b))==4
    s=h['surface'];order=[k for k in surfaces if k!=s]+[s]
    rows=np.array([[idx[k,m,t,name]for name in a+b] for k in order for m in keys for t in ['low','medium','high','max']])
    assert len(np.unique(rows))==480
    assert np.array_equal(rows[:,:2].flatten(),old['idx_'+h['fold']])
    return rows[:,:2].flatten(),pks[rows[:,2]]-pks[rows[:,3]]
def policy():
    cache=load('results/purchase.npz');details=iter(read('results/purchases.csv'))
    count=0
    for n,h in enumerate(read('results/purchase_index.csv')):
        _,gap=group(h);u=int(h['first'])
        code=old[h['fold']+'.future.'+h['seed']].reshape(120,2,-1)
        x=code[:,u];x2=np.column_stack([x,code[:,1-u]])
        scale=abs(gap[:96]).mean(0)
        z=gap/scale
        margin=np.empty((96,2));v=np.empty_like(margin)
        for j in range(4):
            out=np.arange(24*j,24*(j+1));tr=np.setdiff1d(np.arange(96),out)
            margin[out]=ridge(x[tr],z[tr],x[out],1)
            v[out]=penalty(z[out],margin[out])-penalty(z[out],ridge(x2[tr],z[tr],x2[out],2))
        eq(margin,cache['oof'][n,:,:,0]);eq(v,cache['oof'][n,:,:,1])
        pre=ridge(x[:96],z[:96],x[96:],1);post=ridge(x2[:96],z[:96],x2[96:],2)
        score=[]
        for j in range(2):
            v1=np.r_[margin[:,j],pre[:,j]]*scale[j]
            f=np.column_stack([x,v1,abs(v1)])
            score.append(ridge(f[:96],v[:,j,None],f[96:],10)[:,0])
        score=np.array(score).T
        eq(cache['test'][n],np.stack([z[96:],pre,post,score],axis=-1))
        e1=penalty(z[96:],pre);e2=penalty(z[96:],post)
        for price,j,model in itertools.product([0,.02,.05,.1,.2],range(2),['old','margin']):
            r=next(details)
            assert r['rule']==model and r['task']==['first3','last3'][j] and float(r['price'])==price
            assert all(r[k]==h[k]for k in h)
            vals=sorted(abs(margin[:,j]))
            cs=[-1.]
            for dec in range(1,10):
                lo=dec*95//10
                cs.append(vals[lo]+(dec*95/10-lo)*(vals[lo+1]-vals[lo]))
            cs.append(np.inf)
            gains=[sum(v[i,j]-price for i in range(96)if abs(margin[i,j])<=b)/96 for b in cs]
            d=next(i for i,q in enumerate(gains)if q>=max(gains)-1e-12)
            assert int(r['decile'])==d
            flag=score[:,j]>price if model=='old' else abs(pre[:,j])<=cs[d]
            change=(e1[:,j]-e2[:,j])*flag
            eq(np.array([float(r[k])for k in ('cost','rate','recovered','introduced','source_gain','random')]),
               np.array([e1[:,j].mean()-change.mean()+price*flag.mean(),flag.mean(),np.maximum(change,0).mean(),
                         -np.minimum(change,0).mean(),gains[d],e1[:,j].mean()*(1-flag.mean())+(e2[:,j].mean()+price)*flag.mean()]))
            count+=1
    assert next(details,None)is None
    print('PASS independent source thresholds, one- and two-probe forecasts, correction and harm',count)
def writer():
    import torch
    from network import Encoder
    torch.set_num_threads(1)
    net=load('results/frozen.npz')
    count=0;error=0
    for f in range(30):
        state=torch.load('results/weights'+str(f)+'.pt',map_location='cpu',weights_only=True)
        ids=net['idx_'+str(f)].astype(int)
        eq(old['idx_'+str(f)],ids)
        x=raw[ids,:64]
        mu=x[:192].mean((0,1));sd=x[:192].std((0,1)).clip(1e-8)
        eq(state['mean'].numpy(),mu);eq(state['scale'].numpy(),sd)
        data=torch.tensor(((x-mu)/sd).transpose(0,2,1).copy(),dtype=torch.float32)
        for k,s in state.items():
            if k in ['mean','scale']:continue
            model=Encoder();model.load_state_dict(s['enc'])
            with torch.no_grad():result=model.eval()(data).numpy()
            err=np.max(abs(result-net[k])/(1+abs(net[k])))
            assert err<1e-4
            error=max(error,err);count+=1
    assert count==540
    print('PASS CPU reload',count,'max normalized deviation',error)
    detail=iter(read('results/writer_detail.csv'))
    store=load('results/writer_predictions.npz')['data']
    last=None
    for i,r in enumerate(read('results/writer_index.csv')):
        ids,d=group(r);f=r['fold'];m=r['method'];key='.'.join([f,m,r['seed']])
        if f!=last:
            last=f
            w=raw[ids,:64];flat=w.reshape(240,-1)
            z=(flat-flat[:192].mean(0))/flat[:192].std(0).clip(1e-8)
            a=np.sqrt(np.sum(w[:,:,:3]**2,axis=2));b=np.sqrt(np.sum(w[:,:,3:]**2,axis=2))
            dif=np.diff(w,axis=1)/w[:192].std((0,1)).clip(1e-8)
            moments=lambda u:[u.mean(1),u.std(1),u.max(1),np.sqrt(np.mean(np.diff(u,axis=1)**2,axis=1))]
            simple=dict(stats=np.array(moments(a)+moments(b)).T,blank=np.zeros((240,8)),bins=a.reshape(-1,8,8).mean(-1),
                 energy=np.c_[np.sqrt((dif**2).mean(1)),np.sqrt((dif**2).mean((1,2))),np.sqrt((dif**2).sum(-1)).max(1)],
                 pca=z@np.linalg.svd(z[:192],full_matrices=False)[2][:8].T)
        x=(simple[m]if m in simple else net[key]if key in net else old[key])[int(r['first'])::2]
        scale=abs(d[:96]).mean(0);p=ridge(x[:96],d[:96],x[96:],1)/scale;y=d[96:]/scale
        eq(store[i],np.stack([p,y],-1))
        for j in range(2):
            t=next(detail)
            assert all(t[k]==r[k]for k in r)
            a=y[:,j].reshape(6,4);b=np.sign(p[:,j]).reshape(6,4)
            def covariance(v,u):return np.mean((v-v.mean())*(u-u.mean()))/2
            m1=covariance(a.mean(1),b.mean(1));d1=covariance(a.mean(0),b.mean(0));ab=covariance(a,b)-m1-d1
            cost=penalty(a,b).mean()
            eq(np.array([float(t[k])for k in ('cost','mass_component','setting_component','interaction','mismatch','vary_mass','vary_setting')]),
               np.array([cost,m1,d1,ab,cost+24/23*covariance(a,b),cost+6/5*(m1+ab),cost+4/3*(d1+ab)]),i)
    assert next(detail,None)is None and i==2639
    print('PASS SVD, sign covariance partition and permutation expectations',2*(i+1))
if __name__=='__main__':
    policy()
    writer()
