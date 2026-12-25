"""External checks. Scalar replay updates each temporal hypothesis separately."""
from evaluate import *
import math
def scalar(tab,obs,hist,yy,fc,policy):
    # family = probability of a sensor and type, times weight of its temporal process
    # b[c,h] holds conditional probability of the malfunction for that process.
    rates={'fast':(1/16,1/16),'mid':(1/48,1/48),'slow':(1/128,1/128)}.get(policy,(1/16,1/128))
    stable=.4
    permanent=[.045,.045,.005,.005]
    family=[[x*2.5,x*2.5] for x in permanent]
    b=[[.5,.5] for i in permanent]
    err=0
    for t,(act,pick,audit,rev,x,y) in enumerate(hist):
        forecast=[]
        for d in [0,32]:
            fail=permanent.copy()
            for i in range(4):
                for j,h in enumerate(rates):
                    # Direct two-state matrix power via scalar recurrence at each lead.
                    q=b[i][j]
                    for _ in range(d):q=(1-q)*h+q*(1-h)
                    fail[i]+=family[i][j]*q
            forecast.extend([fail[0]+fail[2],fail[1]+fail[3]])
        forecast.extend([sum(sum(v) for v in family),sum(v[1] for v in family)])
        err=max(err,max(abs(v-float(u)) for v,u in zip(forecast,fc[t])))
        code=obs[t,pick]
        pair=[8,8]
        if act and (act>2)==pick:pair[(act-1)%2]=x
        if audit>=0:
            assert pair[audit]==8
            pair[audit]=y
        z=np.searchsorted(tab.lib.m.edges[code],yy[t,pick],side='right')
        like=tab.lib.like[code,pair[0],pair[1],z]
        stable*=like[0]
        for i,k in enumerate([1,2,4,5]):
            permanent[i]*=like[k]
            for j,h in enumerate(rates):
                bad=b[i][j]*like[k]
                den=bad+(1-b[i][j])*like[0]
                assert den>0
                b[i][j]=((1-h)*bad+h*(den-bad))/den
                family[i][j]*=den
            if policy=='equal':family[i]=[sum(family[i])/2]*2
        total=stable+sum(permanent)+sum(sum(v) for v in family)
        assert total>0
        stable/=total
        for i in range(4):
            permanent[i]/=total
            family[i]=[u/total for u in family[i]]
    assert err<=1e-7,(err,policy)
    return err
def oracle_checks(tab,va,scale):
    cases=['fast_s','slow_p','rev_s','stable']
    mem,read,y,state=material(va,tab,scale,2,1051209,cases)
    steps=832
    mem,read,y,state=[v[:steps] for v in [mem,read,y,state]]
    path,fc=interact(tab,mem,read,y)
    # Actions in exogenous slots must not depend on physical belief.
    m=tab.lib.m
    eligible=slots(tab)[mem[...,0],mem[...,1]]
    baseline=m.avg[mem[...,1]]<m.avg[mem[...,0]]
    for i in range(len(CORE)):
        assert not path[:,i,:,0][eligible].any()
        np.testing.assert_array_equal(path[:,i,:,1][eligible],baseline[eligible])
    all_err=[]
    for i,p in enumerate(WATCH):
        for j in [0,2,4,6]:
            all_err.append(scalar(tab,mem[:,j],path[:,0,j],y[:,j],fc[:,i,j],p))
    print('Scalar forecast check',len(all_err)*steps,'pre-observation vectors. Peak absolute error',max(all_err),flush=True)
    n=mem.shape[1]
    ix=np.arange(n)
    t=np.arange(steps)[:,None]
    act,pick,audit,rev,x,v=path[:,0].transpose(2,0,1)
    mask=np.full_like(read,99)
    a,b=np.where(act>0)
    mask[a,b,(act[a,b]>2).astype(int),(act[a,b]-1)%2]=x[a,b]
    a,b=np.where(audit>=0)
    mask[a,b,pick[a,b],audit[a,b]]=v[a,b]
    visible=np.full_like(y,np.nan)
    visible[t,ix,pick]=y[t,ix,pick]
    other,post=interact(tab,mem,mask,visible,['memory'])
    np.testing.assert_array_equal(path[:,0],other[:,0])
    np.testing.assert_array_equal(fc,post)
    print('Unobserved readings and unchosen outcomes masked, agent and witnesses identical.',flush=True)
    t0=397
    o=mem.copy()
    r=read.copy()
    outcome=y.copy()
    o[t0:]=3-o[t0:]
    r[t0:]=7-r[t0:]
    outcome[t0:]+=.93
    p,est=interact(tab,o,r,outcome)
    np.testing.assert_array_equal(path[:t0],p[:t0])
    np.testing.assert_array_equal(fc[:t0+1],est[:t0+1])
    print('Future mutation leaves previous decisions and the pre-step forecast unchanged.',flush=True)
    # Explicit unskipped posterior policies for extreme and mixtures on all 16 pairs.
    rng=np.random.default_rng(1098231)
    codes=np.tile(np.array(list(np.ndindex(4,4))),(60,1))
    dist=rng.dirichlet(origin(),len(codes))
    prior=dist@maps(FAST,SLOW)[1]
    a,lookup,r,slot=task(tab,codes,prior,slots(tab))
    b,ref,rv,_=response(tab,codes,1-prior[:,:2],prior[:,2:4])
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(r,rv)
    np.testing.assert_array_equal(lookup[a==0,8],ref[a==0,8])
    np.testing.assert_array_equal(lookup[a>0],ref[a>0])
    print('960 independent states agree with unpruned decisions.',flush=True)
def accounting():
    series=rows('series')
    assert len(series)==10080
    lookup={(r['case'],r['policy'],r['rep']):r for r in series}
    assert len(lookup)==len(series)
    for r in series:
        k=(r['case'],'retime',r['rep'])
        if r['policy']=='memory':
            for name in ['review','press','slide']:assert r[name]==lookup[k][name]
        fee=.08*(int(r['task'])+int(r['review']))/3072
        assert abs(float(r['loss'])-float(r['regret'])-fee)<1e-10
        assert int(r['anymis'])==int(int(r['mis'])>0)
    for name,source,metric,policies in [('tests','forecasts','future',WATCH),('contrasts','series','loss',ARMS)]:
        values=rows(source)
        for ref in policies[1:]:
            def avg(a):
                v=[float(r[metric]) for r in values if r['case'] in MAIN and r['policy']==a]
                assert len(v)==192
                return math.fsum(v)/192
            delta=avg(ref)-avg('memory')
            x=next(r for r in rows(name) if r['metric']==metric and r['ref']==ref and r['group']=='main' and r['policy']=='memory')
            assert abs(float(x['diff'])-delta)<1e-10
    print('10,080 ledgers and 17 paired mean contrasts verified with scalar code.',flush=True)
def main():
    lib,va,_,scale=load()
    oracle_checks(Tables(lib),va,scale)
    accounting()
if __name__=='__main__':run_once('audit',main)
