"""Response to contradictory speed evidence, using only past posterior odds."""
from evaluate import *
POLS=['memory','alarm','clip','recent','equal']
TYPES=['ff','fs','sf','ss']
COUNT=96
SEED=1082507
def worlds(tab,te,scale):
    mem,read,y,_=material(te,tab,scale,COUNT,SEED,STATIC)
    rng=np.random.default_rng(SEED+789)
    n=COUNT
    k=np.arange(n)%2
    switch=rng.integers(1024,1793,n)
    chance=rng.random((T,n))
    active0=rng.integers(0,2,n)
    parts=[]
    visible=[]
    for name in TYPES:
        h=np.where(np.arange(T)[:,None]<switch,1/(12 if name[0]=='f' else 192),1/(12 if name[1]=='f' else 192))
        flip=chance<h
        flip[0]=active0
        state=np.cumsum(flip,axis=0)%2
        parts.append((state[:,:,None]>0)&(k[None,:,None]==np.arange(2)))
        failed=read[:,n+n*k+np.arange(n)]
        visible.append(np.where(state[:,:,None,None]>0,failed,read[:,:n]))
    m=np.tile(np.arange(n),4)
    exposed=rng.random((T,n))<.25
    return mem[:,m],np.concatenate(visible,1),y[:,m],np.concatenate(parts,1),switch[m],exposed[:,m]
class Test:
    def __init__(self,model,n):
        self.high=np.zeros((n,4))
        self.low=np.zeros((n,4))
        self.alarm=np.flatnonzero(model.p=='alarm')
        self.clip=np.flatnonzero(model.p=='clip')
    def apply(self,model):
        flag=np.zeros(len(model.p),bool)
        for ix in [self.alarm,self.clip]:
            v=model.dist[ix,5:].reshape(-1,2,2,4)
            z=v.sum(2)
            m=z.sum(1)
            odds=np.log(np.maximum(z[:,1],1e-300))-np.log(np.maximum(z[:,0],1e-300))
            limit=np.log(10.)
            if ix is self.alarm:
                self.high=np.maximum(self.high,odds)
                self.low=np.minimum(self.low,odds)
                fire=(((odds>0)&(self.high-odds>=limit))|((odds<0)&(odds-self.low>=limit)))&(m>.5)
                if not fire.any():continue
                flag[ix]=fire.any(1)
                self.high[fire]=0
                self.low[fire]=0
                fraction=np.full_like(m,.5)
            else:
                fire=np.abs(odds)>limit
                if not fire.any():continue
                fraction=np.where(odds>0,10/11,1/11)
            shares=np.stack([1-fraction,fraction],1)
            dist=np.divide(v,z[:,:,None,:],out=np.full_like(v,.5),where=z[:,:,None,:]>0)
            updated=dist*(m[:,None,None,:]*shares[:,:,None,:])
            v=np.where(fire[:,None,None,:],updated,v)
            model.dist[ix,5:]=v.reshape(-1,16)
        return flag
def run(tab,mem,read,y,exposed):
    n=mem.shape[1]
    f=Filter(tab,n,POLS)
    gate0=Test(f,n)
    ids=np.tile(np.arange(n),len(POLS))
    r=np.arange(len(ids))
    free=slots(tab)
    val=voi(tab)
    path=np.empty((T,len(r),7),np.int8)
    forecasts=np.empty((T,len(r),3),np.float32)
    high=tab.lib.high.argmax(0)
    assert (tab.lib.high.sum(0)==1).all()
    for t in range(T):
        x0=mem[t,ids]
        q=f.predict()
        forecasts[t,:,:2]=q[:,4:6]
        forecasts[t,:,2]=np.divide(q[:,7],q[:,6],out=np.full(len(r),.5),where=q[:,6]>0)
        a,branch,rev,eligible=task(tab,x0,q,free)
        x=first_read(a,ids,read[t])
        pick=branch[r,x]
        code=x0[r,pick]
        if exposed is None:req=need(q,code,val,eligible,np.zeros(len(r),bool))
        else:req=np.where(eligible&exposed[t,ids],high[code],-1)
        extra=shutter(read[t],ids,pick,req)
        s,p=direct(a,pick,x,req,extra)
        f.update(code,s,p,y[t,ids,pick])
        flags=gate0.apply(f)
        path[t]=np.column_stack([a,pick,req,rev,x,extra,flags])
    np.testing.assert_allclose(f.dist.sum(1),1.,rtol=0,atol=1.e-10)
    return path.reshape(T,len(POLS),n,7),forecasts.reshape(T,len(POLS),n,3)
def experiment(tab,raw,scale):
    mem,read,y,state,start,coins=worlds(tab,raw,scale)
    out=[]
    n=COUNT
    t=np.arange(T)[:,None]
    j=np.arange(len(start))
    for mode,bonus in [('own',None),('extra',coins)]:
        path,fc=run(tab,mem,read,y,bonus)
        if bonus is not None:
            for i in range(1,len(POLS)):np.testing.assert_array_equal(path[:,0,:,2],path[:,i,:,2])
        after=t>=start
        for i,a in enumerate(POLS):
            for u0,u1 in [(0,n),(2*n,3*n)]:
                x0=np.arange(n)+u0
                x1=np.arange(n)+u1
                same=~after[:,x0]
                np.testing.assert_array_equal(path[:,i,x0][same],path[:,i,x1][same])
                np.testing.assert_array_equal(fc[:,i,x0][same],fc[:,i,x1][same])
            act,pick,audit,rev,x,extra,alert=path[:,i].transpose(2,0,1)
            task0=act>0
            paid=audit>=0
            np.testing.assert_array_equal(x,np.where(task0,read[t,j,(act>2).astype(int),(act-1)%2],MISS))
            np.testing.assert_array_equal(extra,np.where(paid,read[t,j,pick,audit],MISS))
            mis=(rev>0)&(pick!=normal_choice(tab.lib.m,mem,act,x))
            reg=y[t,j,pick]-y.min(2)
            fee=PRICE*(task0.astype(int)+paid)
            cost=reg+fee
            slow=fc[-512:,i,:,2].astype(float).mean(0)
            forecast=((fc[:-32,i,:,:2].astype(float)-state[32:])**2).sum(2)
            truth=np.repeat([s[1]=='s' for s in TYPES],n)
            d=dict(at=start,loss=cost.mean(0),after=(cost*after).sum(0)/after.sum(0),
                 fee=fee.mean(0),regret=reg.mean(0),task=task0.sum(0),review=paid.sum(0),
                 report=alert.any(0),before=(alert&~after).any(0),response=(alert&after).any(0),
                 anymis=mis.any(0),right=np.where(truth,slow>.5,slow<.5),slow=slow,
                 future=(forecast*after[:-32]).sum(0)/after[:-32].sum(0))
            for h,name in enumerate(TYPES):
                sl=slice(h*n,h*n+n)
                out+=list(record({k:v[sl] for k,v in d.items()},mode+'_'+name,a,0))
        print(clock(),mode,'paired prefixes, paid readings, outcomes checked.',flush=True)
        del path,fc
    return out
def stats(raw,check):
    data=index(raw,POLS,COUNT,[m+'_'+t for m in ['own','extra'] for t in TYPES])
    w=weights(COUNT,1087801)
    summary=[]
    tests=[]
    for mode in ['own','extra']:
        for panel,names in [('same',['ff','ss']),('swap',['fs','sf'])]+[(c,[c]) for c in TYPES]:
            values={}
            for a in POLS:
                tables=[data[mode+'_'+x,a] for x in names]
                v=values[a]={k:sum(d[k] for d in tables)/len(tables) for k in tables[0]}
                np.testing.assert_allclose(v['fee'],PRICE*(v['task']+v['review'])/T,rtol=0,atol=1e-12)
                np.testing.assert_allclose(v['loss'],v['fee']+v['regret'],rtol=0,atol=1e-12)
                summary.append(dict(group=mode+'_'+panel,policy=a,
                     **{k:v[k].mean() if not (k=='right' and a=='equal') else '' for k in v}))
            for best,ref in [('alarm',x) for x in POLS if x!='alarm']+[('clip','memory'),('recent','memory')]:
                for metric in ['after','loss','fee','future','right','anymis']:
                    if 'equal' in (best,ref) and metric=='right':continue
                    d=(values[ref][metric]-values[best][metric])*(-1 if metric=='right' else 1)
                    tests.append(dict(group=mode+'_'+panel,policy=best,ref=ref,metric=metric,**ci(d,w)))
    table('doubt_summary',summary,check,'diagnostics')
    table('doubt_paired',tests,check,'diagnostics')
def main():
    verify='--verify' in sys.argv
    if not verify:assert not Path('diagnostics/doubt.csv').exists()
    lib,_,te,scale=load()
    print(clock(),'Speed doubt',flush=True)
    raw=experiment(Tables(lib),te,scale)
    table('doubt',raw,verify,'diagnostics')
    stats(raw,verify)
if __name__=='__main__':run_once('doubt',main)
