"""Batch simulation and scoring. Run from work/probe7d, Python -B src/trial.py."""
from control import *
from contexts import T,World,worldcase,bank,NULL,CASES,save,stamp
import hashlib,csv

VALID=771403
TEST=773119
BOOT=774223

def load():
    assert hashlib.sha256(Path('results/bank.csv').read_bytes()).hexdigest()=='a0ecf4a7efa37eb4da656fe2b11e540c3f55ac3a0a531a2c35401ae0d8402401'
    tr,va,te,scale=bank()
    lib=Library(tr,scale)
    return lib,va,te,scale

def run(lib,mem,read,feedback,pols,cut,controller=Controller):
    n=mem.shape[1]
    batch=np.tile(np.arange(n),len(pols))
    a=controller(lib,pols,n,cut)
    history=np.empty((len(mem),len(batch),5),np.int8)
    peaks=np.zeros(len(batch))
    for t in range(len(mem)):
        act=a.request(mem[t,batch])
        peaks=np.maximum(peaks,a.peak)
        first=np.full(len(batch),MISS,int)
        q=np.flatnonzero(act>0)
        first[q]=read[t,batch[q],(act[q]>2).astype(int),(act[q]-1)%2]
        pick=a.select(first)
        review,extra=a.review()
        second=np.full(len(batch),MISS,int)
        q=np.flatnonzero(review>=0)
        second[q]=read[t,batch[q],pick[q],review[q]]
        history[t]=np.column_stack([act,pick,review,extra,a.mode])
        a.observe(second,feedback[t,batch,pick])
    return history.reshape(len(mem),len(pols),n,5),peaks.reshape(len(pols),n)

def calibration(lib,va,scale,pols=ADAPT,seed=VALID,controller=Controller,prefix=''):
    w=World(va,lib.m,scale,96,seed)
    rec=[]
    cuts=[]
    for case in NULL:
        worldcase(w,lib.m,case)
        history,peaks=run(lib,w.obs[...,0],w.read,w.feedback,pols,1.,controller)
        assert (history[...,4]==-1).all()
        for i,pol in enumerate(pols):
            q=np.quantile(peaks[i],.95,method='higher')
            cuts.append(dict(case=case,policy=pol,cut=q,mean_buy=history[:,i,:,3].sum(0).mean()))
            for j,x in enumerate(peaks[i]):
                rec.append(dict(case=case,policy=pol,rep=j,peak=x))
        print(stamp(),'validation',case,flush=True)
    gate=max(.5,max(r['cut'] for r in cuts))
    for r in cuts:r['gate']=gate
    save(prefix+'calibration',rec)
    save(prefix+'thresholds',cuts)
    return gate

def score(w,case,start,k,pols,history,peaks):
    rows=[]
    t=np.arange(T)[:,None]
    j=np.arange(w.n)
    active=(t>=start)&(t<start+768)&(start>=0)
    post=(t>=start+768)&(t<start+1152)&(start>=0)
    isflip=case.startswith(('rev_','half_'))
    floor=w.y.min(2)
    for i,name in enumerate(pols):
        act,pick,audit,new,mode=history[:,i].transpose(2,0,1)
        assert ((new==0)|(audit>=0)).all() and np.all((pick==0)|(pick==1))
        task=act>0
        original=(audit>=0)&(new==0)
        picked=w.y[t,j,pick]
        regret=picked-floor
        cost=regret+PRICE*(task.astype(int)+original+new)
        changed=mode>=0
        first=np.where(changed.any(0),changed.argmax(0),T)
        chan=mode[np.minimum(first,T-1),j]
        correct=(first>=start)&(first<start+384)&(chan==k)&isflip
        wrong=changed&~(active&(mode==k)&isflip)
        oldpick=history[:,0,:,1]
        oldact=history[:,0,:,0]
        fields=dict(onset=start,peak=peaks[i],first=first,chan=chan,any_switch=changed.any(0),
                    early=(first<start),hit=correct,wrong=wrong.any(0),
                    wrong_steps=wrong.sum(0),mode_steps=changed.sum(0),
                    useful_steps=(changed&~wrong).sum(0),post_steps=(post&changed).sum(0),
                    task=task.sum(0),review=original.sum(0),buy=new.sum(0),
                    buy_s=((new==1)&(audit==0)).sum(0),during_buy=(new*active).sum(0),
                    events=((np.diff(np.vstack([np.full(w.n,-1),mode]),axis=0)!=0)&changed).sum(0),
                    pick_changes=(pick!=oldpick).sum(0),action_changes=(act!=oldact).sum(0),
                    regret=regret.mean(0),loss=cost.mean(0),
                    event_loss=(cost*active).sum(0)/768,post_loss=(cost*post).sum(0)/384)
        for r in range(w.n):
            rows.append(dict(case=case,policy=name,rep=r,**{key:int(v[r]) if v.dtype.kind in 'biu'
                            else float(v[r]) for key,v in fields.items()}))
    return rows

def test(lib,te,scale,gate,pols=POL,seed=TEST,controller=Controller,prefix='',cases=CASES):
    w=World(te,lib.m,scale,128,seed)
    rows=[]
    for case in cases:
        start,k=worldcase(w,lib.m,case)
        history,peaks=run(lib,w.obs[...,0],w.read,w.feedback,pols,gate,controller)
        rows+=score(w,case,start,k,pols,history,peaks)
        print(stamp(),'test',case,flush=True)
    save(prefix+'series',rows)

def main():
    print(stamp(),'begin',sys.version,np.__version__,flush=True)
    lib,va,te,scale=load()
    save('stakes',[dict(channel=k,truth=truth,ignore=r[0],reverse=r[1],gap=lib.penalty[k,s])
           for k in range(2) for s,truth in enumerate(['iid','reverse']) for r in [lib.risks[k][s]]])
    print(stamp(),'risks',lib.penalty,flush=True)
    gate=calibration(lib,va,scale)
    print(stamp(),'frozen',gate,flush=True)
    test(lib,te,scale,gate)
    print(stamp(),'done',flush=True)

if __name__=='__main__':
    lock=Path('results/trial.lock')
    lock.touch(exist_ok=False)
    try:main()
    finally:lock.unlink()
