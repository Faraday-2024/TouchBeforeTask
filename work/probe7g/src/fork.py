"""Common prefix and one early/late/omitted additional verification, followed for 384 steps."""
from stress import *
from scoring7e import resamples,read
ARMS=['early4','late64','none']
CASES=STRESS+both('temp')+both('r100')
SAMPLE=128
WINDOW=384

class Fork(Retry):
    def __init__(self,tab,n,pols):
        assert pols==ARMS
        super().__init__(tab,n,pols)
        self.regular[:]=True
        self.seen=np.zeros_like(self.age,dtype=bool)
        self.fork=np.full(len(self.p),-1)
        self.channel=np.zeros(len(self.p),int)
        self.already=np.zeros(len(self.p),bool)
        self.pause=np.repeat([4,64,T],n)
    def propose(self,t,a):
        # Use the dispute rule only up to the common branch point.
        self.regular=self.fork<0
        audit,buy,add=super().propose(t,a)
        ok=(audit<0)&(a.c<4)&self.high[self.channel,a.code]
        again=(self.fork>=0)&~self.already&ok&(t>self.fork+self.pause)
        assert not (again&add).any()
        fork=add&self.seen[self.r,audit]
        self.fork[fork]=t
        self.channel[fork]=audit[fork]
        self.point=fork
        self.again=again
        self.seen[add,audit[add]]=True
        self.already|=again
        add[again]=True
        audit[again]=self.channel[again]
        self.q=q=np.flatnonzero(fork)
        self.before=a.dist[a.local[q]]
        return audit,buy,add
    def update(self,t,a,extra,fb):
        q=np.flatnonzero(a.c>=4)
        self.seen[q,(a.a[q]-1)%2]=False
        _,_,big,_=super().update(t,a,extra,fb)
        return self.point,self.again,big,self.channel

def score(w,case,h):
    n=w.n
    t=np.arange(T)[:,None]
    j=np.arange(n)
    point=h[:,0,:,9]>0
    assert (point.sum(0)<=1).all()
    at=np.where(point.any(0),point.argmax(0),T)
    eligible=at<T-WINDOW
    after=(t>at)&(t<=at+WINDOW)
    assert ((after.sum(0)==WINDOW)==eligible).all()
    k=h[np.minimum(at,T-1),0,j,12]
    big=(h[:,0,:,11]>0).any(0)
    fields=dict(at=at,eligible=eligible,big=big,channel=np.where(at<T,k,-1))
    for i,name in enumerate(ARMS):
        z=h[:,i]
        act,pick,audit,buy,add,s,p,rev,x,f,again,b,ch=z.transpose(2,0,1)
        np.testing.assert_array_equal(z[t<=at],h[:,0][t<=at])
        assert np.array_equal(f>0,point)
        assert np.all(again.sum(0)<=1)
        assert np.array_equal((add>0)&(t>at),again>0)
        assert not ((again>0)&(t<=at+[4,64,T][i])).any()
        assert not ((again>0)&(audit!=k)).any()
        first=np.where(again.any(0),again.argmax(0),T)
        before=t<first
        if name!='none':np.testing.assert_array_equal(z[before],h[:,2][before])
        raw=w.y[t,j,pick]-w.y.min(2)
        fee=PRICE*((act>0).astype(int)+(audit>=0))
        used=(act>0)&((act-1)%2==k)&((act>2)==pick)
        for field,v in [('cost',raw+fee),('raw',raw),('fee',fee),('daily',used),('paid',again)]:
            fields[name+'_'+field]=(after*v).sum(0)/(WINDOW if field in ['cost','raw','fee'] else 1)
        fields[name+'_wait']=np.where(first<T,first-at,-1)
    return list(unpack(case,'fork',fields))

def summarize():
    rows=read('fork_series')
    assert len(rows)==len(CASES)*SAMPLE
    samples=resamples(SAMPLE,836339)
    out=[]
    comp=[]
    bycase={c:[r for r in rows if r['case']==c] for c in CASES}
    for group,cs in [('all',CASES)]+[(s,both(s)) for s in ['temp','long','pulse','r100']]+[(k,[k]) for k in CASES]:
        def arr(f):
            return np.array([[float(r[f]) for r in bycase[c]] for c in cs])
        ok=arr('eligible').astype(bool)
        big=arr('big').astype(bool)
        a,b,skip=[arr(k+'_cost') for k in ARMS]
        chosen=np.where(big,a,b)
        for subset,selected in [('all',ok),('large',ok&big),('small',ok&~big)]:
            n=selected.sum()
            if not n:continue
            s=dict(group=group,subset=subset,total=ok.size,triggered=int((arr('at')<T).sum()),
                   complete=int(ok.sum()),n=int(n),large=int((selected&big).sum()))
            for name in ARMS:
                for f in ['cost','fee','raw','paid','daily','wait']:
                    v=arr(name+'_'+f)
                    if f=='wait':
                        z=v[selected&(arr(name+'_paid')>0)]
                        s[name+'_'+f]=z.mean() if len(z) else ''
                    else:s[name+'_'+f]=v[selected].mean()
            s['based']=chosen[selected].mean()
            out.append(s)
        if not ok.any():continue
        # Centred permutation contrast is evaluated analytically for every bootstrap draw.
        def totals(x):
            v=ok*x
            return np.vstack([v.sum(1)[None,:],samples@v.T*SAMPLE])
        totals_by_case=totals(1)
        count=totals_by_case.sum(1)
        nz=count>0
        large=totals(big)
        p=np.divide(large,totals_by_case,out=np.zeros_like(large),where=totals_by_case>0)
        costs=totals(chosen)
        effects={'shuffle':p*totals(a)+(1-p)*totals(b)-costs,'early4':totals(a)-costs,
            'late64':totals(b)-costs,'none':totals(skip)-costs}
        def add(key,num,den):
            ok2=den>0
            if not ok2[0]:return
            x=num.sum(1)[ok2]/den[ok2]
            lo,hi=np.quantile(x[1:],[.025,.975])
            comp.append(dict(group=group,contrast=key,n=int(den[0]),replicates=len(x)-1,
                             mean=x[0],lo=lo,hi=hi))
        for key,delta in effects.items():add(key+'_minus_based',delta,count)
        add('late_minus_early_large',totals((b-a)*big),large.sum(1))
        add('late_minus_early_small',totals((b-a)*~big),(totals_by_case-large).sum(1))
        add('late_minus_early',totals(b-a),count)
        add('none_minus_early',totals(skip-a),count)
        add('none_minus_late',totals(skip-b),count)
    save('fork_summary',out)
    save('fork_paired',comp)
    print(stamp(),'verified assignment and pairing',len(rows),flush=True)
def main():
    assert not Path('results/fork_series.csv').exists()
    lib,_,te,scale=load()
    tab=Tables(lib)
    w=World(te,lib.m,scale,SAMPLE,835891)
    rows=[]
    for c in CASES:
        stress_scene(w,lib.m,c)
        h=run(tab,w.obs[...,0],w.read,w.feedback,ARMS,Fork)
        rows+=score(w,c,h)
        del h
        print(stamp(),c,'prefix checked',flush=True)
    save('fork_series',rows)
    summarize()
if __name__=='__main__':execute('fork',main)

