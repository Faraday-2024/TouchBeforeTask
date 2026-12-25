"""Separate scalar fits and independent checks of the post hoc findings."""
from audit import read,check,data
import numpy as np, csv
def ridge(x,y,s,q):
    u=x[s];m=u.mean(0);scale=np.maximum(u.std(0),1e-8)
    A=(u-m)/scale
    dual=np.linalg.solve(A@A.T+np.eye(len(A)),y[s]-y[s].mean(0))
    return y[s].mean(0)+(x[q]-m)/scale@A.T@dual
def scale(a,b):
    a=a.flatten();b=b.flatten()
    return 0. if a@a<1.e-15 else min(1,max(0,float(a@b/(a@a))))
def factors(x,y):return np.array([scale(u,v)for u,v in zip(x,y)])
def main():
    m,tgt,early,late,_=data()
    a=np.array([int(r['action']=='rotation')for r in m])
    dates=np.array([float(r['start'])for r in m])
    labels=np.array([r['content'] for r in m])
    with np.load('data/real.npz')as z:
        x=np.stack([np.bincount(z['index'+str(i)]//(2944*8),weights=z['value'+str(i)],minlength=18)[2:10]/8 for i in range(300)])
    y=late-early[:,0,None]
    u=x-x.mean(1,keepdims=True)
    d={(int(r['fold']),int(r['action']),r['method'],int(r['seed'])):r for r in read('results/diag.csv')}
    linear={(int(r['fold']),int(r['action']),r['method']):r for r in read('results/linear.csv')}
    ss={(int(r['fold']),int(r['action']),int(r['seed']),int(r['which'])):r for r in read('results/selection.csv')}
    assert (len(d),len(linear),len(ss))==(880,140,240)
    cache={}
    with np.load('results/codes.npz')as code,np.load('results/heads.npz')as heads:
        for i,cat in enumerate(sorted(set(labels))):
            for src in (0,1):
                f=i*3+src
                s=np.flatnonzero((a==src)&(labels!=cat))
                for k in (0,1):
                    q=np.flatnonzero((a==k)&(labels==cat))
                    q=q[dates[q].argsort()]
                    g=y[q[4:]];ref=np.square(g).mean()
                    def mse(h):return np.square(h-g).mean()
                    def verify_mse(name,value,w):
                        r=d.pop((f,k,name,seed))
                        check([value,ref,value/ref,np.mean(w)],[float(r[j])for j in ['mse','ref','ratio','weight']],name)
                    def verify(name,pred,w=1):verify_mse(name,mse(pred),w)
                    def lin(name,value,w):
                        r=linear.pop((f,k,name))
                        check([value,ref,value/ref,np.mean(w)],[float(r[j])for j in ['mse','ref','ratio','weight']],name)
                    seed=0
                    av=np.tile(y[s].mean(0),(30,1));rr=ridge(x,y,s,q)
                    verify('carry',0.,0);verify('ridge',rr[4:]);verify('source_prior',av[4:])
                    lin('ridge',mse(rr[4:]),1)
                    for cnt in [1,4]:
                        verify('fresh'+str(cnt),y[q[:cnt]].mean(0),0)
                        w=scale(av[:cnt],y[q[:cnt]])
                        verify('prior_gate'+str(cnt),w*av[4:],w)
                        w=scale(rr[:cnt],y[q[:cnt]])
                        lin('ridge_gate'+str(cnt),mse(w*rr[4:]),w)
                    w0=factors(rr[:4],y[q[:4]])
                    sw=(rr[:4]**2).sum(1).argmax()
                    lin('ridge_buy',mse(w0[sw]*rr[4:]),w0[sw])
                    lin('ridge_uniform',np.mean([mse(w*rr[4:])for w in w0]),w0)
                    pr=factors(np.tile(u[s].mean(0),(26,1)),u[q[4:]])
                    verify('prior_self',av[4:]*pr[:,None],pr)
                    lin('ridge_template',mse(rr[4:]*pr[:,None]),pr)
                    xo=np.stack([ridge(np.delete(x,j,axis=1),x[:,j],s,q[4:])for j in range(8)],axis=1)
                    wm=factors(xo-xo.mean(1,keepdims=True),u[q[4:]])
                    lin('ridge_mask',mse(rr[4:]*wm[:,None]),wm)
                    def cache_item(method,seed,pred,weight):
                        cache[(cat,k,src,method,seed)]=(g,pred,weight)
                    cache_item('linear',0,rr[4:],wm)
                    rid=np.random.default_rng(881+37*f+k)
                    seq=rid.permutation(26);swap=np.arange(26);swap[seq]=np.roll(seq,1)
                    shuffled=np.take_along_axis(u[q],rid.random((30,8)).argsort(1),axis=1)
                    for seed in (11,37,83):
                        key=f'{f}.residual.{seed}'
                        out=heads[key].astype(float);p=out[q]
                        z=code[key].astype(float)
                        re=ridge(z,u,s,q[4:])
                        verify('memory',p[4:])
                        verify('source_average_pred',out[s].mean(0))
                        verify('wrong_record',p[4:][swap])
                        for name,w in [('self',factors(re,u[q[4:]])),('template_self',pr),('time_shuf',factors(re,shuffled[4:]))]:
                            verify(name,p[4:]*w[:,None],w)
                            if name=='self':cache_item('neural',seed,p[4:],w)
                        cache_item('mixed',seed,p[4:],wm)
                        for cnt in (1,4):
                            w=scale(p[:cnt],y[q[:cnt]])
                            verify('gate'+str(cnt),p[4:]*w,w)
                            verify('bias'+str(cnt),p[4:]+y[q[:cnt]].mean(0)-p[:cnt].mean(0))
                        w=factors(p[:4],y[q[:4]])
                        en=np.square(p[:4]).sum(1)
                        loss=np.array([mse(o*p[4:])for o in w])
                        for j in range(4):
                            r=ss.pop((f,k,seed,j))
                            check([loss[j]/ref,w[j],en[j],int(en.argmax()==j)],[float(r[l])for l in ['ratio','weight','energy','picked']])
                        verify_mse('buy',loss[en.argmax()],w[en.argmax()])
                        verify_mse('uniform',loss.mean(),w)
    assert not (d or ss or linear)
    print('PASS: 880 diagnostics, 240 possible acquisitions, 140 linear control rows.')
    rows=[]
    for (c,k,src,method,seed),(g,p,w)in cache.items():
        g2,p2,w2=cache[c,k,1-src,method,seed]
        check(g,g2)
        ref=np.mean(g*g)
        direct=np.mean((p*w[:,None]-g)**2)
        rnd=np.mean((p[None,:,:]*w[:,None,None]-g[None,:,:])**2)
        pair=(np.mean((p*w2[:,None]-g)**2)+direct)*.5
        rows.append(dict(content=c,action=k,source=src,method=method,seed=seed,scenario='same' if k==src else 'new',weight=w.mean(),
                         reference=ref,raw=np.mean((p-g)**2)/ref,actual=direct/ref,within=rnd/ref,across=pair/ref))
    with open('results/attribution.csv','x',newline='')as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for method in ['neural','linear','mixed']:
        for case in ['same','new']:
            z=[r for r in rows if r['method']==method and r['scenario']==case]
            print(method,case,*[round(np.mean([r[k]for r in z]),5)for k in ['weight','raw','actual','within','across']])
if __name__=='__main__':main()
