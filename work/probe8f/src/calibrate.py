"""Post-result feedback attribution. No use of the neural decision test."""
from external import *
def coeff(p,y,axis):
    den=(p*p).sum(axis=axis)
    return np.clip(np.divide((p*y).sum(axis=axis),den,out=np.zeros_like(den),where=den>1.e-15),0.,1.)
def support():
    rng=np.random.default_rng(1029)
    groups=rng.random((40,24)).argsort(1).reshape(-1,4)
    allq=np.arange(24)
    test=np.stack([np.setdiff1d(allq,x)for x in groups])
    assert np.all(np.bincount(test.ravel())==200)and np.all(np.bincount(groups.ravel())==40)
    return groups,test
def main():
    w,_=data();rows,surfaces,moves,grid=meta()
    series=np.linalg.norm(w[:,:,:3],axis=2).reshape(480,16,8).mean(2)
    x=series[:,:8];delta=series[:,8:]-x.mean(1,keepdims=True)
    picks,test=support()
    out=[];support_rows=[];allw=[]
    for g,s,q in splits():
        if g['case']!='new':continue
        p,confidence,z=predict(x,delta,s,q)
        label=delta[q]
        # Precompute cumulative costs. Each held record contributes equally.
        pt=p[test];yt=label[test]
        ref=np.mean(yt**2)
        assert np.isclose(ref,np.mean(label**2))
        oof=[]
        for i in range(4):
            ix=np.arange(96)//24==i
            oof.append(ridge(x,delta,s[~ix],s[ix]))
        source=coeff(np.concatenate(oof),delta[s],(0,1))
        c1=coeff(p[picks],label[picks],2)
        c4=coeff(p[picks],label[picks],(1,2))
        def record(m,cost,weight,count):
            out.append(dict(**g,method=m,labels=count,cost=np.mean(cost),base=ref,ratio=np.mean(cost)/ref,weight=np.mean(weight)))
        def apply(weight):return ((yt-weight*pt)**2).mean((1,2))
        record('carry',apply(0),0,0);record('ridge',apply(1),1,0)
        record('source',apply(source),source,0)
        record('check',apply(confidence[test][:,:,None]),confidence,0)
        one=np.stack([apply(c1[:,j,None,None])for j in range(4)],1)
        record('random1',one,c1,1)
        energy=(p[picks]**2).sum(2)
        for method,which in [('energy1',energy.argmax(1)),('doubt1',confidence[picks].argmin(1))]:
            idx=np.arange(len(which)),which
            record(method,one[idx],c1[idx],1)
        record('gate4',apply(c4[:,None,None]),c4,4)
        record('fresh4',np.square(yt-label[picks].mean(1,keepdims=True)),0.,4)
        oracle=coeff(p,label,1)
        record('oracle',apply(oracle[test][:,:,None]),oracle,-1)
        allw.append(np.column_stack([q,confidence,oracle,(p**2).sum(1),np.square(label).mean(1)-np.square(p-label).mean(1)]))
        support_rows.append(np.column_stack([c1,c4,one,apply(c4[:,None,None]),energy,confidence[picks]]))
    save('results/calibration.csv',out)
    np.savez_compressed('results/support.npz',test=test,picks=picks,weights=allw,records=support_rows)
    for m in dict.fromkeys(r['method']for r in out):
        h=[r for r in out if r['method']==m];base=[r for r in out if r['method']=='ridge']
        print(m,round(np.mean([r['ratio']for r in h]),5),round(sum(r['cost']for r in h)/sum(r['base']for r in h),5),
          sum(x['cost']<y['cost']for x,y in zip(h,base)),sum(x['ratio']<1.-1e-10 for x in h),round(np.mean([r['weight']for r in h]),5))
if __name__=='__main__':main()
