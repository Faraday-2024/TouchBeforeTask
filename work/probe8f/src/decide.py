"""Post-freeze decision stage. A second probe is bought using only first-probe evidence at test."""
from shared import *
import time
seeds=[11,37,83]
neural=['future','shuffle','recon','delta','latent','rank','random']
simple=['pca','bins','stats','blank','wide']
methods=neural+simple
models=[(m,k)for m in neural for k in seeds]+[(m,0)for m in simple]
prices=[0.,.02,.05,.10,.20]
tasks=['first3','last3']
def baseline(x):
    u=x.reshape(240,-1)
    s=u[:192]
    h=(u-s.mean(0))/np.maximum(s.std(0),1e-8)
    a=np.linalg.norm(x[:,:,:3],axis=2);b=np.linalg.norm(x[:,:,3:],axis=2)
    def moments(z):return [z.mean(1),z.std(1),z.max(1),np.sqrt((np.diff(z,axis=1)**2).mean(1))]
    # PCA basis fitted to the 192 training probes only.
    v=np.linalg.svd(h[:192],full_matrices=False)[2]
    return dict(pca=h@v[:8].T,bins=a.reshape(240,8,8).mean(2),stats=np.stack(moments(a)+moments(b),1),
                blank=np.zeros((240,8)),wide=h)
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
def evaluate(z,delta,which):
    z=z.reshape(120,2,-1)
    x=z[:,which];b=z[:,1-which];both=np.concatenate([x,b],axis=1)
    gap=np.empty_like(delta);value=np.empty_like(delta)
    inner=np.repeat(np.arange(4),24)
    avg=abs(delta).mean(0)
    assert np.all(avg>0)
    for k in range(4):
        s=np.flatnonzero(inner!=k);q=np.flatnonzero(inner==k)
        p1=lin(x[s],delta[s],1)(x[q])
        p2=lin(both[s],delta[s],2)(both[q])
        gap[q]=p1
        value[q]=(penalty(delta[q],p1)-penalty(delta[q],p2))/avg
    p1=lin(x[:96],delta,1)(x[96:])
    gate=np.zeros_like(p1)
    qtile=[]
    for j in range(2):
        rule=lin(features(x[:96],gap[:,j]),value[:,j],10)
        gate[:,j]=rule(features(x[96:],p1[:,j]))
        qtile.append(np.quantile(abs(gap[:,j]),[.25,.75]))
    # Only for offline evaluation now that the gate score is fixed.
    second=lin(both[:96],delta,2)
    p2=second(both[96:])
    alt=second(np.column_stack([np.repeat(x[96:],24,0),np.tile(b[96:],(24,1))])).reshape(24,24,2)
    assert np.allclose(alt[np.arange(24),np.arange(24)],p2)
    # Repeated first-probe control: doubling the penalty exactly cancels duplication.
    repeated=lin(np.tile(x[:96],2),delta,2)(np.tile(x[96:],2))
    assert np.allclose(repeated,p1,rtol=1e-6,atol=1e-7)
    return p1,p2,gate,alt,np.array(qtile).T,avg
def rowstats(y,u,v,mis,score,low,high,price):
    take=score>price
    rate=take.mean()
    err=np.where(take,v,u)
    first=u.mean()
    second=v.mean()
    total=err.mean()+price*rate
    random=(1-rate)*first+rate*second+price*rate
    return dict(cost=total,regret=err.mean(),rate=rate,stop=first,always=second+price,uniform=random,
                mismatch=np.where(take,mis,u).mean()+price*rate,
                oracle=np.minimum(u,v+price).mean(),base_gap=abs(y).mean(),
                low_count=int(low.sum()),low_take=int(take[low].sum()),high_count=int(high.sum()),high_take=int(take[high].sum()))
def main():
    _,_,_,grid=meta()
    with np.load('results/codes.npz',allow_pickle=False)as f:
        codes={k:f[k]for k in f.files}
    assert len(codes)==660
    w,_=data()
    # Two choice tasks introduced here. No target action measurements are used by the encoders.
    peak=np.stack([np.linalg.norm(w[:,:,i:i+3],axis=2).max(1)for i in [0,3]],1)
    raw=[];episodes=[];pred=[];combos=[];total=time.monotonic()
    for g,tr,te,r,q in paired():
        f=g['fold'];idx=codes['idx_'+str(f)]
        assert np.array_equal(idx,np.r_[tr.flatten(),te.flatten()])
        controls=baseline(w[idx,:64])
        delta=peak[r[:,0]]-peak[r[:,1]]
        true=peak[q[:,0]]-peak[q[:,1]]
        for m,sd in models:
            z=controls[m]if sd==0 else codes[f'{f}.{m}.{sd}'].astype(float)
            assert z.shape==(240,384 if m=='wide'else 8) and np.isfinite(z).all()
            for u in (0,1):
                head=dict(**g,first=u,method=m,seed=sd)
                p,v,sc,alt,quart,unit=evaluate(z,delta,u)
                combos.append(head)
                for j,task in enumerate(tasks):
                    y=true[:,j]/unit[j]
                    p1=p[:,j]/unit[j];p2=v[:,j]/unit[j]
                    e=penalty(y,p1);e2=penalty(y,p2)
                    swapped=penalty(y[:,None],alt[:,:,j])
                    wrong=(swapped.sum(1)-np.diag(swapped))/23
                    low=abs(p[:,j])<=quart[0,j];high=abs(p[:,j])>=quart[1,j]
                    pred.append(np.stack([y,p1,p2,sc[:,j],wrong,low,high],1))
                    for price in prices:
                        metrics=rowstats(y,e,e2,wrong,sc[:,j],low,high,price)
                        raw.append(dict(**head,task=task,price=price,unit=unit[j],**metrics))
        print('score',f,round(time.monotonic()-total,2),flush=True)
    assert len(raw)==15600
    save('results/choices.csv',raw);save('results/scenario.csv',combos)
    np.savez_compressed('results/decision.npz',values=np.stack(pred).reshape(len(combos),2,24,7))
    fields=['cost','regret','rate','stop','always','uniform','mismatch','oracle','base_gap','low_count','low_take','high_count','high_take']
    blocks=aggregate(raw,['surface','fold','first','method','task','price'],fields)
    stats=aggregate(blocks,['method','task','price'],fields)
    surfaces=aggregate(blocks,['surface','method','task','price'],fields)
    save('results/choice_summary.csv',stats);save('results/choice_surfaces.csv',surfaces)
    save('results/choice_seeds.csv',aggregate([v for v in raw if v['price']==.05],['method','task','seed'],fields))
    checks=[]
    for task in tasks:
        p={(r['method'],r['surface']):r for r in surfaces if r['task']==task and r['price']==.05}
        names=sorted(set(k[1]for k in p))
        chosen=np.array([p['future',c]['cost'] for c in names])
        for ctrl in ['stop','always','uniform','mismatch','shuffle','recon','pca','stats','bins','blank','wide']:
            own=ctrl in ['stop','always','uniform','mismatch']
            ref=np.array([p['future',c][ctrl]if own else p[ctrl,c]['cost']for c in names])
            win=int(sum(ref>chosen))
            need=0 if ctrl in ['always','mismatch']else 4
            checks.append(dict(task=task,control=ctrl,chosen=chosen.mean(),reference=ref.mean(),gain=(ref-chosen).mean(),
                               wins=win,required=need,passed=int(win>=need and chosen.mean()<ref.mean())))
    save('results/choice_gates.csv',checks)
    print('price 0.05')
    for r in stats:
        if r['price']==.05:print(r['method'],r['task'],*[round(r[k],5)for k in fields[:7]])
    for task in tasks:
        print(task,[(r['control'],r['wins'],r['passed'])for r in checks if r['task']==task])
if __name__=='__main__':main()
