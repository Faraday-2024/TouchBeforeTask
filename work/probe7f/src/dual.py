"""Independent closed-loop validation and two history sources for one-step cross-evaluation."""
from trial7f import *
from scoring7e import read,groups,resamples,ci,combine
RIVALS=['joint','ends','map','three','scalar','swap']
HOSTS=['joint','ends']
R=48
EV=levels(0,40,80,100)
BLOCKS={'primary':levels(40,80),'independent':levels(0),'full':levels(100),'low':levels(40),'high':levels(80)}
BLOCKS.update({c:[c] for c in EV})
def permutation():
    out=np.tile(np.arange(12),(12,1))
    for peak in range(12):
        for start in [2,7]:
            ix=[j for j in range(start,start+5) if j!=peak]
            out[peak,ix]=ix[::-1]
        assert sorted(out[peak])==list(range(12)) and out[peak,peak]==peak
    return out
PERM=permutation()

def new_weights(dist,h,labels):
    A,B=weights(dist,h,labels)
    u=labels=='scalar'
    c=A[u]-B[u]
    A[u]=np.maximum(c,0.)
    B[u]=np.maximum(-c,0.)
    u=labels=='swap'
    z=dist[u]
    flipped=np.take_along_axis(z,PERM[z.argmax(1)],axis=1)
    B[u]=flipped[:,2:].reshape(-1,2,5)@LEVELS
    return A,B

class Stress(Joint):
    def __init__(self,tab,n):
        super().__init__(tab,[s if s in DIRECT else 'joint' for s in RIVALS],n,gate(),shadows=False)
        self.pols=np.repeat(RIVALS,n)
        self.kinds=np.tile(self.pols,3)
        self.sources=np.concatenate([self.idx]+[np.tile(np.flatnonzero(self.pols==v),
                                     len(RIVALS)) for v in HOSTS])
        assert np.array_equal(self.vec,self.idx)

    def request(self,mem):
        assert self.stage==0
        self.mem=mem
        q=self.sources
        A,B=new_weights(self.dist[q],self.h[q],self.kinds)
        act,pick,rev,_=response(self.tab,mem[q],A,B)
        self.a=act[:len(self.idx)]
        self.reverse=rev[:len(self.idx)]
        self.all_actions=act
        self.tables=pick
        self.stage=1
        return self.a
    def select(self,x):
        assert self.stage==1 and np.array_equal(x==MISS,self.a==0)
        self.first=x
        pick=self.tables[self.idx,x]
        self.code=self.mem[self.idx,pick]
        seen=(self.a>0)&((self.a>2)==pick)
        self.c=np.where(seen,4+32*((self.a-1)%2)+8*self.code+x,self.code)
        self.stage=2
        return pick

def replay(tab,mem,read,fb):
    n=mem.shape[1]
    agent=Stress(tab,n)
    rows=np.tile(np.arange(n),len(RIVALS))
    logged=np.empty((len(mem),len(rows),5),np.int8)
    copies=np.tile(rows,2)
    aux=np.empty((len(mem),len(copies),2),np.int8)
    for t in range(len(mem)):
        a=agent.request(mem[t,rows])
        first=first_read(a,rows,read[t])
        pick=agent.select(first)
        audit,extra=agent.review()
        second=np.full(len(rows),MISS,int)
        u=np.flatnonzero(audit>=0)
        second[u]=read[t,rows[u],pick[u],audit[u]]
        logged[t]=np.column_stack([a,pick,audit,extra,agent.reverse])
        agent.observe(second,fb[t,rows,pick])
        actions=agent.all_actions[len(rows):]
        x=first_read(actions,copies,read[t])
        aux[t,:,0]=actions
        aux[t,:,1]=agent.tables[len(rows):][np.arange(len(x)),x]
    real=logged.reshape(len(mem),len(RIVALS),n,5)
    others=aux.reshape(len(mem),len(HOSTS),len(RIVALS),n,2)
    for h,name in enumerate(HOSTS):
        j=RIVALS.index(name)
        np.testing.assert_array_equal(real[:,j,:,:2],others[:,h,j])
    return real,others

def evaluate(w,m,case,event,trace,sim):
    start,k,strength,duration=event
    t=np.arange(T)[:,None]
    j=np.arange(w.n)
    floor=w.y.min(2)
    base=m.avg[w.obs[...,0]].argmin(2)
    direct=w.y[t,j,base]
    window=(t>=start)&(t<start+duration)
    valid=strength>0
    out=[]
    for i,name in enumerate(RIVALS):
        a,pick,audit,extra,rev=trace[:,i].transpose(2,0,1)
        measured=a>0
        target=measured&(((a-1)%2)==k)&window
        rev=rev.astype(bool)
        wrong=rev&~(target&valid)
        observed=w.y[t,j,pick]
        fee=PRICE*(measured.astype(int)+(audit>=0))
        bill=observed-floor+fee
        data=dict(loss=bill.mean(0),regret=(observed-floor).mean(0),fee=fee.mean(0),
                task=measured.sum(0),review=((audit>=0)&(extra==0)).sum(0),extra=extra.sum(0),
                channel=target.sum(0),unrelated=(target&~valid).sum(0),
                ordinary_on_rev=(target&valid&~rev).sum(0),reverse=rev.sum(0),
                wrong=wrong.sum(0),any_wrong=wrong.any(0),
                wrong_cost=((observed-direct+PRICE)*wrong).mean(0))
        for h,host in enumerate(HOSTS):
            act,decision=sim[:,h,i].transpose(2,0,1)
            raw=w.y[t,j,decision]-floor
            data[host+'_raw']=raw.mean(0)
            data[host+'_fee']=PRICE*(act>0).mean(0)
            data[host+'_one']=data[host+'_raw']+data[host+'_fee']
        out+=list(unpack(case,name,data))
    return out

def process():
    d=groups(read('dual_series'),'policy')
    boot=resamples(R,817705)
    summary=[]
    pairs=[]
    for label,cases in BLOCKS.items():
        def get(pol,f):return combine(d,cases,pol,f)
        for name in RIVALS:
            result=dict(case=label,policy=name)
            for f in ['loss','fee','regret','task','review','extra','reverse','channel','unrelated',
                      'ordinary_on_rev','wrong','any_wrong','wrong_cost']+[
                    h+end for h in HOSTS for end in ['_one','_fee','_raw']]:
                result[f]=get(name,f).mean()
            result['wrong_per_reverse']=result['wrong']/result['reverse'] if result['reverse'] else ''
            result['excess_per_wrong']=result['wrong_cost']*T/result['wrong'] if result['wrong'] else ''
            np.testing.assert_allclose(result['fee'],PRICE*sum(result[f] for f in ['task','review','extra'])/T,atol=1e-12)
            np.testing.assert_allclose(result['loss'],result['fee']+result['regret'],atol=1e-12)
            summary.append(result)
            if name=='joint':continue
            for metric in ['loss','regret','fee','joint_one','ends_one','joint_raw','ends_raw',
                           'joint_fee','ends_fee']:
                pairs.append(dict(case=label,ref=name,metric=metric,**ci(get(name,metric)-get('joint',metric),boot)))
    save('dual_summary',summary)
    save('dual_paired',pairs)

def main():
    lib,_,te,scale=load()
    tab=Tables(lib)
    w=World(te,lib.m,scale,R,817331)
    records=[]
    for case in EV:
        event=environment(w,lib.m,case)
        trace,alt=replay(tab,w.obs[...,0],w.read,w.feedback)
        records.extend(evaluate(w,lib.m,case,event,trace,alt))
        print(stamp(),case,'both host actions verified',flush=True)
    save('dual_series',records)
    process()
if __name__=='__main__':execute('dual',main)
