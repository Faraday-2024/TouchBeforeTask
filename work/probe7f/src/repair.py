"""Exploratory intervention following the divergence of immediate and long-horizon losses."""
from trial7f import *
from scoring7e import resamples,ci
from control import fixed_policy
import io
NAMES=['joint','map','dispute','clock','once']
def simulate(tab,mem,read,feedback):
    n=mem.shape[1]
    count=len(NAMES)*n
    ids=np.tile(np.arange(n),len(NAMES))
    idx=np.arange(count)
    names=np.repeat(NAMES,n)
    a=Joint(tab,['joint','map','joint','joint','joint'],n,gate(),shadows=False)
    health=fixed_policy(tab.lib.m,tab.lib.m.pred)[0]
    age=np.zeros((count,2),int)
    spent=np.zeros(count,bool)
    trace=np.empty((len(mem),count,9),np.int16)
    for t in range(len(mem)):
        code=mem[t,ids]
        act=a.request(code)
        x=first_read(act,ids,read[t])
        pick=a.select(x)
        audit,extra=a.review()
        free=(audit<0)&(a.c<4)
        high=tab.lib.high[:,a.code].T
        wish=health[code[:,0],code[:,1]]
        k=(wish-1)%2
        conflict=(wish>0)&((act==0)|(((act-1)%2)!=k))
        directed=((names=='dispute')|((names=='once')&~spent))&conflict&high[idx,k]
        score=np.where(high,age,-1)
        wait=(names=='clock')&(score.max(1)>=64)
        target=np.where(wait,score.argmax(1),k)
        add=free&(directed|wait)
        spent|=add
        audit[add]=target[add]
        y=np.full(count,MISS,int)
        u=np.flatnonzero(audit>=0)
        y[u]=read[t,ids[u],pick[u],audit[u]]
        observed=(a.c>=4)
        signal=(act-1)%2
        s=(audit==0)|(observed&(signal==0))
        p=(audit==1)|(observed&(signal==1))
        age[:,0]=np.where(s,0,age[:,0]+1)
        age[:,1]=np.where(p,0,age[:,1]+1)
        trace[t]=np.column_stack([act,pick,audit,extra,add,age[:,0],age[:,1],a.reverse,x])
        a.observe(y,feedback[t,ids,pick])
    return trace.reshape(len(mem),len(NAMES),n,9)

def evaluate(w,case,h):
    j=np.arange(w.n)
    t=np.arange(T)[:,None]
    out=[]
    once=h[:,4]
    repeated=h[:,2]
    paid=once[...,4]>0
    trigger=paid.any(0)
    first=np.where(trigger,paid.argmax(0),T)
    assert not (paid.sum(0)>1).any()
    assert np.array_equal(trigger,(repeated[...,4]>0).any(0))
    before=t<first
    until=t<=first
    np.testing.assert_array_equal(once[before],h[:,0][before])
    np.testing.assert_array_equal(once[until],repeated[until])
    np.testing.assert_array_equal(once[until,:2],h[:,0][until,:2])
    k=once[np.minimum(first,T-1),j,2]
    eligible=first<T-128
    follow=(t>first)&(t<=first+128)
    for i,pol in enumerate(NAMES+['withheld']):
        r=h[:,i if pol!='withheld' else 0]
        act,pick,audit,extra,add,s,p,rev,x=r.transpose(2,0,1)
        pay=act>0
        if pol=='withheld':add=paid.astype(int)
        original=(audit>=0)&(extra==0)&(r[...,4]==0)
        if pol!='withheld':
            np.testing.assert_array_equal(original.astype(int)+extra+add,(audit>=0).astype(int))
        cost=w.y[t,j,pick]-w.y.min(2)+PRICE*(pay.astype(int)+original+extra+add)
        evidence=np.where(k==0,s==0,p==0)
        a=np.maximum(s,p)
        data=dict(loss=cost.mean(0),task=pay.sum(0),review=original.sum(0),
                  buy=extra.sum(0),add=add.sum(0),reverse=rev.sum(0),longest=a.max(0),
                  stale=(a>128).sum(0),ever=(a>128).any(0),first=first,eligible=eligible,
                  channel=np.where(trigger,k,-1),again=(evidence&follow).sum(0),
                  next_loss=(cost*follow).sum(0)/128)
        out+=list(unpack(case,pol,data))
    return out

def save_check(name,rows):
    buf=io.StringIO(newline='')
    wr=csv.DictWriter(buf,fieldnames=rows[0].keys())
    wr.writeheader()
    wr.writerows(rows)
    file=Path('diagnostics')/(name+'.csv')
    if '--verify' in sys.argv:
        assert buf.getvalue().encode('utf8')==file.read_bytes()
        print('Matched',file,flush=True)
    else:
        file.parent.mkdir(exist_ok=True)
        with file.open('xb') as f:f.write(buf.getvalue().encode('utf8'))

def summarize(rows):
    out=[]
    pairs=[]
    full=resamples(64,818957)
    for case in dict.fromkeys(x['case'] for x in rows):
        d={name:[r for r in rows if r['case']==case and r['policy']==name] for name in NAMES+['withheld']}
        def col(pol,f):return np.array([r[f] for r in d[pol]])
        np.testing.assert_allclose(col('withheld','loss')-col('joint','loss'),col('once','add')*PRICE/T,
                                rtol=0,atol=1e-12)
        ok=col('once','eligible').astype(bool)
        sample=resamples(ok.sum(),818957) if ok.any() else None
        for name in d:
            r=dict(case=case,policy=name,triggered=int(col('once','add').sum()),eligible=int(ok.sum()))
            for f in ['loss','task','review','buy','add','reverse','longest','stale','ever']:
                r[f]=col(name,f).mean()
            for f in ['again','next_loss']:r[f]=col(name,f)[ok].mean() if ok.any() and name in ['once','withheld'] else ''
            out.append(r)
        for pol,ref in [('dispute','joint'),('clock','joint'),('once','joint'),('once','withheld'),
                        ('dispute','map'),('clock','map'),('dispute','clock')]:
            metrics=['loss','stale','longest']
            if ref=='withheld' and ok.any():metrics+=['again','next_loss']
            for f in metrics:
                diff=col(ref,f)-col(pol,f)
                if f in ['again','next_loss']:stats=ci(diff[ok],sample)
                else:stats=ci(diff,full)
                pairs.append(dict(case=case,policy=pol,ref=ref,metric=f,**stats))
    save_check('repair_series',rows)
    save_check('repair_summary',out)
    save_check('repair_paired',pairs)

def main():
    lib,_,te,scale=load()
    tab=Tables(lib)
    w=World(te,lib.m,scale,64,818523)
    rows=[]
    for case in ['stable']+levels(0,60,100):
        environment(w,lib.m,case)
        log=simulate(tab,w.obs[...,0],w.read,w.feedback)
        rows+=evaluate(w,case,log)
        print(stamp(),case,'matched through first additional contact',flush=True)
    summarize(rows)
if __name__=='__main__':main()
