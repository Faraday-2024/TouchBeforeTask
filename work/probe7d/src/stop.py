"""Exploratory branch pair, withhold just the first supplemental reading, both pay."""
from trial import *
from stats7d import cutoff
import io
SEED=779523
def branch(lib,mem,read,feedback,gate):
    n=mem.shape[1]
    batch=np.tile(np.arange(n),2)
    a=Controller(lib,['value','value'],n,gate)
    hist=np.empty((len(mem),2*n,5),np.int8)
    start=np.full(n,T,int)
    chan=np.full(n,-1,int)
    code=np.full(n,-1,int)
    again=np.zeros(2*n,bool)
    for t in range(len(mem)):
        act=a.request(mem[t,batch])
        first=np.full(len(batch),MISS,int)
        q=np.flatnonzero(act)
        first[q]=read[t,batch[q],(act[q]>2).astype(int),(act[q]-1)%2]
        pick=a.select(first)
        review,buy=a.review()
        hist[t]=np.column_stack([act,pick,review,buy,a.mode])
        initial=np.flatnonzero((start==T)&buy[:n])
        start[initial]=t
        chan[initial]=review[initial]
        code[initial]=a.code[initial]
        # Charge both. Mask only the initial reading in the second copy, before feedback.
        a.audit[initial+n]=-1
        second=np.full(len(batch),MISS,int)
        q=np.flatnonzero(a.audit>=0)
        second[q]=read[t,batch[q],pick[q],review[q]]
        a.observe(second,feedback[t,batch,pick])
        if len(initial):
            both=np.r_[initial,initial+n]
            k=chan[batch[both]]
            c=code[batch[both]]
            prob=a.h[both,k+1]+a.h[both,k+4]
            again[both]=(prob>.5)&(64*lib.value(a.h[both],k,c)>PRICE)
    hist=hist.reshape(T,2,n,5)
    before=np.arange(T)[:,None]<=start
    np.testing.assert_array_equal(hist[:,0][before],hist[:,1][before])
    for arm in range(2):
        paid=hist[:,arm,:,3]
        np.testing.assert_array_equal(np.where(paid.any(0),paid.argmax(0),T),start)
    return hist,start,chan,code,again.reshape(2,n)
def contrast(x,rng):
    inds=rng.integers(0,len(x),(20000,len(x)))
    return [float(x.mean()),*np.quantile(x[inds].mean(1),[.025,.975])]
def output(name,rows):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    target=Path('extra')/(name+'.csv')
    data=s.getvalue().encode('utf8')
    if '--verify' in sys.argv:
        assert target.read_bytes()==data
        print(name,'matched.',flush=True)
    else:
        target.parent.mkdir(exist_ok=True)
        with target.open('xb') as f:f.write(data)
def main():
    lib,_,te,scale=load()
    gate=cutoff()
    w=World(te,lib.m,scale,128,SEED)
    rng=np.random.default_rng(SEED+651)
    out=[]
    details=[]
    for case in ['rev_s','rev_p','iid_s','iid_p']:
        worldcase(w,lib.m,case)
        hist,at,k,c,again=branch(lib,w.obs[...,0],w.read,w.feedback,gate)
        delta=np.arange(T)[:,None]-at
        eligible=at<T-48
        count=[]
        loss=[]
        for arm in range(2):
            act,pick,review,buy,mode=hist[:,arm].transpose(2,0,1)
            count.append((((delta>=1)&(delta<=48))*buy).sum(0))
            regret=np.take_along_axis(w.y,pick[...,None],axis=-1)[...,0]-w.y.min(2)
            loss.append((regret+PRICE*((act>0).astype(int)+(review>=0))).mean(0))
        r=dict(case=case,none=(at==T).sum(),late=((at<T)&~eligible).sum(),pairs=eligible.sum())
        for arm,name in enumerate(['real','withheld']):
            r[name+'_count']=count[arm][eligible].mean()
            r[name+'_same']=again[arm][eligible].sum()
            r[name+'_loss']=loss[arm].mean()
        for name,x in [('fewer',(count[1]-count[0])[eligible]),
                       ('same_drop',(again[1].astype(int)-again[0])[eligible]),
                       ('net',loss[1]-loss[0])]:
            r[name],r[name+'_lo'],r[name+'_hi']=contrast(x,rng)
        out.append(r)
        for j in range(w.n):
            info=dict(case=case,rep=j,first=at[j],eligible=int(eligible[j]),sensor=k[j],code=c[j])
            for arm,name in enumerate(['real','withheld']):
                info[name+'_count']=count[arm][j] if eligible[j] else ''
                info[name+'_same']=int(again[arm,j]) if at[j]<T else ''
                info[name+'_loss']=loss[arm][j]
            details.append(info)
        print(stamp(),case,'matched through purchase, eligible',r['pairs'],flush=True)
    output('first',details)
    output('stop',out)
if __name__=='__main__':main()
