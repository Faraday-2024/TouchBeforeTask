"""Independently recover joins, dual decisions, prices, the OOF value estimator and all aggregate gates."""
from audit import *
from collections import defaultdict
def pair_lost(d,p):
    return abs(d)*((p*d<0).astype(float)+.5*(p==0))
def main():
    files=rows('data/trials.csv')
    scenarios=rows('results/scenario.csv')
    vals=rows('results/choices.csv')
    assert len(scenarios)==1560 and len(vals)==15600
    with np.load('data/real.npz')as data:w=data['wrench']
    with np.load('results/codes.npz')as z:codes={k:z[k].astype(float)for k in z.files}
    with np.load('results/decision.npz')as u:stored=u['values']
    by={(r['surface'],int(r['mass']),r['dyn'],r['action']):int(r['id'])for r in files}
    surfaces=sorted(set(r['surface']for r in files))
    masses=sorted(set(int(r['mass'])for r in files))
    peaks=np.stack([np.sqrt((w[:,:,j:j+3]**2).sum(-1)).max(1)for j in (0,3)],1)
    actions=set(r['action']for r in files)
    last=-1
    for n,r in enumerate(scenarios):
        f=int(r['fold']);u=int(r['first']);method=r['method']
        if f!=last:
            last=f
            cat=r['surface']
            c=[s for s in surfaces if s!=cat]+[cat]
            assert set(r[j]for j in ['option0','option1','probe0','probe1'])==actions
            ids=list(itertools.product(c,masses,['low','medium','high','max']))
            def join(k):return np.array([by[s,m,d,r[k]]for s,m,d in ids])
            idx=np.stack([join('probe0'),join('probe1')],1)
            np.testing.assert_array_equal(idx.flatten(),codes[f'idx_{f}'])
            delta=peaks[join('option0')]-peaks[join('option1')]
            x=w[idx.flatten(),:64];a=np.sqrt((x[:,:,:3]**2).sum(2));b=np.sqrt((x[:,:,3:]**2).sum(2))
            def stat(v):return [v.mean(1),v.std(1),v.max(1),np.linalg.norm(np.diff(v),axis=1)/np.sqrt(63)]
            raw=x.reshape(240,-1)
            h=(raw-raw[:192].mean(0))/raw[:192].std(0).clip(1e-8)
            # Independent PCA via source Gram matrix.
            eig,V=np.linalg.eigh(h[:192]@h[:192].T)
            proj=(h@h[:192].T@V[:,-8:])/np.sqrt(eig[-8:].clip(1e-12))
            controls={'pca':proj,'stats':np.stack(stat(a)+stat(b),1),'blank':np.zeros((240,8)),'wide':h,'bins':a.reshape(240,8,8).mean(2)}
        z=(controls[method] if method in controls else codes[f"{f}.{method}.{r['seed']}"]).reshape(120,2,-1)
        x1=z[:,u];xm=np.hstack([x1,z[:,1-u]])
        ds=delta[:96];unit=np.mean(abs(ds),0)
        first=svd(x1[:96],ds,x1[96:]);two=svd(xm[:96],ds,xm[96:],2)
        per=np.empty((96,2));target=np.empty_like(per)
        for k in range(4):
            test=np.arange(24*k,24*k+24);train=np.delete(np.arange(96),test)
            per[test]=svd(x1[train],ds[train],x1[test])
            b=svd(xm[train],ds[train],xm[test],2)
            target[test]=(pair_lost(ds[test],per[test])-pair_lost(ds[test],b))/unit
        vals2=np.hstack([np.repeat(x1[96:],24,0),np.tile(z[96:,1-u],(24,1))])
        other=svd(xm[:96],ds,vals2,2).reshape(24,24,2)
        for j in (0,1):
            yy=delta[96:,j]/unit[j];est=first[:,j]/unit[j];alt=two[:,j]/unit[j]
            z1=np.c_[x1[:96],per[:,j],abs(per[:,j])];z2=np.c_[x1[96:],first[:,j],abs(first[:,j])]
            score=svd(z1,target[:,j],z2,10)
            mismatch=pair_lost(yy[:,None],other[:,:,j])[~np.eye(24,dtype=bool)].reshape(24,23).mean(1)
            l,h=np.percentile(abs(per[:,j]),[25,75]);lo=abs(first[:,j])<=l;hi=abs(first[:,j])>=h
            check(stored[n,j,:,:5],np.c_[yy,est,alt,score,mismatch],(n,j,'pred'))
            if method!='blank':
                np.testing.assert_array_equal(stored[n,j,:,5:],np.c_[lo,hi])
            u1=pair_lost(yy,est);u2=pair_lost(yy,alt)
            for k,cost in enumerate([0.,.02,.05,.1,.2]):
                row=vals[n*10+j*5+k];assert row['method']==method and int(row['fold'])==f and int(row['seed'])==int(r['seed'])
                assert float(row['price'])==cost and row['task']==['first3','last3'][j]
                take=score>cost
                # Near exact zero at price zero can differ under arithmetic with a different LAPACK.
                if np.any(np.abs(score-cost)<1e-10):take=stored[n,j,:,3]>cost
                loss=np.where(take,u2,u1)
                ref=[loss.mean()+cost*take.mean(),loss.mean(),take.mean(),u1.mean(),u2.mean()+cost,
                     (u1.mean()*(24-take.sum())+(u2.mean()+cost)*take.sum())/24,np.where(take,mismatch+cost,u1).mean(),np.minimum(u1,u2+cost).mean(),unit[j]]
                check([float(row[k])for k in ['cost','regret','rate','stop','always','uniform','mismatch','oracle','unit']],ref,(n,j,k))
    print('PASS: 1560 probe settings, 3120 signed predictions per block family, 15600 price rows')
    ref=defaultdict(list)
    for row in vals:
        if float(row['price'])!=.05:continue
        for name in ['cost','stop','always','uniform','mismatch']:
            ref[row['task'],row['surface'],row['method'],name].append(float(row[name]))
    decisions=rows('results/choice_gates.csv')
    assert len(decisions)==22
    for row in decisions:
        t=row['task'];d=row['control']
        model,loss=('future',d)if d in ['stop','always','uniform','mismatch']else (d,'cost')
        dif=[np.mean(ref[t,s,model,loss])-np.mean(ref[t,s,'future','cost'])for s in surfaces]
        wins=sum(v>0 for v in dif)
        check(float(row['gain']),np.mean(dif))
        assert int(row['wins'])==wins and bool(int(row['passed']))==(wins>=int(row['required']) and np.mean(dif)>0)
    print('PASS: 22 paired decision checks')
if __name__=='__main__':main()
