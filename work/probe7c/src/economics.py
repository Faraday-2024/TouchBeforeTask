"""Exploratory accounting conditional on correctly timed detection, not a deployable policy."""
from contexts import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze import read,column
import csv

def refit(m,k):
    # Rows are original marginal bins, columns are reflected marginal bins.
    pred=m.pred.copy()
    for code in range(4):
        mass=m.pk[k,code]
        end=mass.cumsum()
        start=end-mass
        joint=np.maximum(0,np.minimum((1-start)[:,None],end)-np.maximum((1-end)[:,None],start))
        np.testing.assert_allclose(joint.sum(0),mass,atol=1e-13)
        np.testing.assert_allclose(joint.sum(1),mass,atol=1e-13)
        pred[k,code]=np.divide(m.pred[k,code]@joint,mass,out=np.full(8,m.avg[code]),where=mass>0)
        np.testing.assert_allclose(pred[k,code]@mass,m.avg[code],atol=1e-12)
    return pred

def known_mapping(m,k,mem,reads):
    pred=refit(m,k)
    costs=np.empty((2,4,4))
    for sensor,i,j in np.ndindex(costs.shape):
        costs[sensor,i,j]=PRICE+m.pk[sensor,i]@np.minimum(pred[sensor,i],m.avg[j])
    a,b=mem[...,0],mem[...,1]
    act=np.argmin([np.minimum(m.avg[a],m.avg[b]),costs[0,a,b],costs[1,a,b],
                   costs[0,b,a],costs[1,b,a]],axis=0)
    expected=m.avg[mem]
    t,n=np.nonzero(act)
    pad=(act[t,n]>2).astype(int)
    channel=(act[t,n]-1)%2
    values=reads[t,n,pad,channel]
    expected[t,n,pad]=pred[channel,mem[t,n,pad],values]
    return expected.argmin(2),act

def save_extra(name,rows):
    d=Path('diagnostics')
    d.mkdir(exist_ok=True)
    with (d/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
def main():
    tr,_,te,scale=bank()
    m=Model6(tr,scale,q=2)
    p=Params(tr,scale,m)
    w=World(te,m,scale,128,HELD)
    boot=np.random.default_rng(754507).integers(0,w.n,(20000,w.n))
    rows=[]
    summary=[]
    for name in ['rev_s','rev_p']:
        t0,k=worldcase(w,m,name)
        tape,obs,b,(supp,blocks,expired,free)=log(m,w.obs[...,0],w.read,w.feedback,w.which,p,w.seed)
        ref=read('fees_'+name)
        scores=read('score_'+name)
        best=w.y.min(2)
        index=np.arange(w.n)
        t=np.arange(T)[:,None]
        orig=w.y[t,index,tape[...,3]]-best+PRICE*((tape[...,4]>0).astype(float)+(tape[...,5]>=0))
        chosen,task=known_mapping(m,k,w.obs[...,0],w.read)
        known=w.y[t,index,chosen]-best+PRICE*(task>0)
        for label in ['base','first','random','value','half']:
            r=[a for a in ref if a['policy']==label]
            hits=[a for a in scores if a['policy']==label and a['threshold']=='own' and a['method']=='sign']
            paid=np.zeros_like(orig,bool) if label=='base' else supp[POL.index(label),:,:,0]>=0
            np.testing.assert_array_equal(t0,column(hits,'t0'))
            np.testing.assert_array_equal(paid.sum(0),column(r,'extra'))
            np.testing.assert_allclose((orig+PRICE*paid).mean(0),column(r,'loss'),rtol=0,atol=1e-12)
            first=column(hits,'first')
            for horizon in [384,768]:
                correct=(first>=t0)&(first<t0+horizon)&(column(hits,'guess')==k)
                if horizon==384:np.testing.assert_array_equal(correct,column(hits,'correct'))
                after=correct&(t>first)
                active=after&(t<t0+768)
                upper=(orig*active).mean(0)
                gain=((orig-known)*active).mean(0)
                assert np.all(gain<=upper+1e-12)
                for charge in ['full','stop_on_correct']:
                    cost=PRICE*np.mean(paid if charge=='full' else paid&~after,axis=0)
                    key=dict(case=name,policy=label,horizon=horizon,charge=charge)
                    s=dict(**key,located=int(correct.sum()),extra=cost.mean(),baseline=orig.mean(),usable=active.sum(0).mean())
                    for field,v in [('ceiling',upper-cost),('mapping',gain-cost)]:
                        low,high=np.quantile(v[boot].mean(1),[.025,.975])
                        s[field]=v.mean()
                        s[field+'_lo']=low
                        s[field+'_hi']=high
                    summary.append(s)
                    for i in index:
                        rows.append(dict(**key,rep=i,success=int(correct[i]),usable=int(active[:,i].sum()),
                            cost=cost[i],perfect_net=upper[i]-cost[i],mapping_net=gain[i]-cost[i]))
        print(stamp(),name,'matched main trace',flush=True)
    save_extra('economics',rows)
    save_extra('economic_summary',summary)
if __name__=='__main__': main()
