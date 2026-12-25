"""Counterfactual timing controls. Uses the same belief filter and prices as the main tables."""
from experiment import *
from active import ROOT
def aligned(model,d,scene,net):
    x,z=observation(d,scene)
    r=x.shape[1]
    ix=np.arange(r)
    rng=np.random.default_rng(9200)
    global_net=(net*model.eligible).sum(1)/model.eligible.sum(1)
    rows=[]
    seq=[]
    for mode in ['adaptive','rotated','belief_only']:
        b=np.full(r,.99)
        keep=np.zeros((T,r),bool)
        due=np.zeros(r,int)
        loss=np.zeros(r)
        task=np.zeros(r)
        for t in range(T):
            a,read,side,free,c=action(model,b,x[t,:,:,0],lambda a:np.where(a==0,0,x[t,ix,(a-1)//2,1+(a-1)%2]))
            if mode=='adaptive':
                pos=b*model.n
                low=np.minimum(pos.astype(int),model.n-1)
                f=pos-low
                decision=((1-f)*net[low,c]+f*net[low+1,c])>1.e-10
            elif mode=='belief_only':
                decision=np.interp(b,model.b,global_net)>1.e-10
            else:
                due+=shifted[t]
                decision=due>0
            paid=decision&~free
            keep[t]=paid
            if mode=='rotated':
                due-=paid
            observed=np.where(free,read,-1)
            observed[paid]=x[t,ix[paid],side[paid],1]
            b=feedback(model,b,c,observed,z[t,ix,side],free|paid,H0)
            task+=a!=0
            truth=d['y'][t]
            loss+=truth[ix,side]-truth.min(1)+PRICE*(a!=0)+PRICE*paid
        if mode=='adaptive':
            original=keep.copy()
            shifted=np.zeros_like(original)
            for j in range(r):
                for offset in rng.permutation(np.arange(T//3,2*T//3)):
                    trial=np.roll(original[:,j],offset)
                    if not trial[-16:].any():
                        shifted[:,j]=trial
                        break
            assert np.array_equal(original.sum(0),shifted.sum(0))
        if mode=='rotated':
            assert np.array_equal(original.sum(0),keep.sum(0))
        for j in range(r):
            rows.append(dict(scene=scene,method=mode,rep=j,total=loss[j]/T,
                   audit_count=keep[:,j].sum(),task_count=task[j]))
            if scene=='recover':
                for t in np.flatnonzero(keep[:,j]):
                    seq.append(dict(method=mode,rep=j,t=t,bad=int(d['fault'][scene][t,j])))
    return rows,seq
def pairs(model,net):
    cases=[]
    # First choice: the business policy selected the previously tested pad after this reading.
    p=.99
    for i,j in np.ndindex(4,4):
        a=model.act[round(p*model.n),i,j]
        if a not in (1,3):
            continue
        side=(a-1)//2
        m=(i,j)[side]
        for d in range(8):
            if model.pick[round(p*model.n),i,j,d]!=side:
                continue
            good=model.healthy[m,d]
            if not good.sum()>0:
                continue
            prob=good/good.sum()
            for y0,y1 in itertools.combinations(np.where(prob>=.03)[0],2):
                ratio=model.lr[m,d,[y0,y1]]
                updated=H0+(1-2*H0)*p*ratio/(p*ratio+1-p)
                # Keep the next candidate set fixed. No task reading for either path.
                for l,r in np.ndindex(4,4):
                    ix=np.rint(model.n*updated).astype(int)
                    if (model.act[ix,l,r]!=0).any():
                        continue
                    pick=model.pick[ix,l,r,0]
                    if pick[0]!=pick[1]:
                        continue
                    c=(l,r)[pick[0]]
                    advantage=np.interp(updated,model.b,net[:,c])
                    if (advantage[0]>1.e-10)==(advantage[1]>1.e-10):
                        continue
                    cases.append(dict(left=i,right=j,action=a,read=d,y0=y0,y1=y1,prob0=prob[y0],prob1=prob[y1],
                        nextL=l,nextR=r,context=c,b0=updated[0],b1=updated[1],net0=advantage[0],net1=advantage[1]))
    if cases:
        save('counterfactual.csv',cases)
    print('eligible flip examples',len(cases))
    p0=np.array([.01,.05,.15,.25,.5,.7,.99])
    s=H0+(1-2*H0)*p0
    assert np.allclose(s,.5+(p0-.5)*(1-2*H0))
if __name__=='__main__':
    import itertools
    tr,va,te,scale=bank()
    m=Learner(tr,scale)
    d=generate(te,scale,m,reps=64,seed=61661)
    net=m.solve()
    pairs(m,net)
    rows=[]
    for scene in ['recover','stable','permanent','short']:
        rr,path=aligned(m,d,scene,net)
        if path:
            save('audit_times.csv',path)
        rows+=rr
    save('timing.csv',rows)
    save('timing_summary.csv',agg(rows))
    for r in agg(rows):
        print(r['scene'],r['method'],round(r['total'],6),round(r['audit_count'],2))
