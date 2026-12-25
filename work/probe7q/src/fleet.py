"""Enumerate full histories under an inspection policy. No simulation in this file."""
from value import *
from functools import lru_cache
B=distribution(.375);D=B.copy();D[-1]+=D[20:28].sum()-distribution(0)[20:28].sum()/2;D[20:28]=distribution(0)[20:28]/2
assert abs(D.sum()-1)<1e-12
def mix(theta):return D+theta*(B-D)
@lru_cache(768)
def oracle(x):
    return Solver(risks(mix(x)))
def tree(dp,force=-1,method='full',start=0,initial=0.):
    # Each leaf is feasible regardless of onset. likelihood is indexed by true onset.
    onset=np.arange(H+1)
    leaves=[]
    def branch(t,p,like,cost,probes,bits,actions,strict):
        while t<H:
            marker=(t==force or dp.delta(t,p,method)>1e-10)
            if marker:
                for bit in (0,1):
                    z=float(update(p,bit))
                    q=np.where((onset<=t)==bit,ACC,1.-ACC)
                    act=z>.5+1.e-11
                    cash=C+(2*(onset>t) if act else 1)
                    new=strict|((p<.9-1.e-10) and (z>=.90-1.e-10) and (onset<=t))
                    branch(t+1,step(z,dp.haz[t]),like*q,cost+cash,probes+[t+1],bits+str(bit),actions+str(int(act)),new)
                return
            act=p>.5+1.e-11
            cost=cost+(2*(onset>t) if act else 1)
            actions+=str(int(act))
            p=step(p,dp.haz[t]);t+=1
        leaves.append((like,cost,probes,bits,actions,strict,p))
    branch(start,initial,np.ones(H+1),np.zeros(H+1),[],'','',np.zeros(H+1,bool))
    assert np.max(abs(sum(a[0] for a in leaves)-1.))<1.e-10
    return leaves
def conditional(leaves):
    return sum(like*cost for like,cost,*_ in leaves)
def breakdown(theta,force=-1,audit=None,record=None):
    dp=oracle(theta);base=mix(theta)
    leaves=tree(dp,force)
    if record is not None:
        for like,cost,probes,bits,actions,_,p in leaves:
            record.append(dict(theta=theta,force=force+1,times=' '.join(map(str,probes)),bits=bits,actions=actions,
             massB=like@B,massD=like@D,mass=like@base,post=theta*(like@B)/(like@base),end=p))
    first=base@conditional(leaves)
    optimal=H-dp.info()[2]
    if force<0:assert abs(first-optimal)<1.e-9
    posterior=0.;pr=0.;bayes=0.;n=0.;mut=0.;gain=0.
    for like,cost,probes,bits,actions,_,p in leaves:
        mass=like@base
        x=theta*(like@B)/mass
        if abs(x-theta)<1e-13:x=theta
        posterior+=x*mass;n+=mass*len(probes)
        if any(i>20 for i in probes):pr+=mass
        bayes+=mass*max(x,1-x)
        if 0<theta<1:mut+=mass*(x*np.log2(x/theta)+(1-x)*np.log2((1-x)/(1-theta)))
        if audit is not None:
            sv=oracle(x)
            gain+=mass*(sv.info()[2]-dp.info()[2])
    assert abs(posterior-theta)<1.e-9
    return dict(theta=theta,force=force+1,first=first,checks=n,late=pr,accuracy=bayes,bits=mut,
                benefit=gain,leaves=len(leaves),last=max(max(r[2],default=0)for r in leaves))
def solve_menu(theta,leaves,menu,horizons):
    trial=[breakdown(theta,t,True,leaves if theta in (.5,.95) and t in (-1,20,27,31) else None)for t in [-1]+list(range(20,H))]
    ref=trial[0];rand={k:float(np.mean([r[k] for r in trial[1:]])) for k in ref}
    rand['theta']=theta;rand['force']=-1
    trial.append(rand)
    for row in trial:
        hit=row['benefit']-ref['benefit']
        fee=row['first']-ref['first']
        row.update(extra=fee,transfer=hit,breakEven=max(0.,fee/hit) if hit>1.e-11 else -1.)
        for count in horizons:row['gain'+str(count)]=count*hit-fee
        menu.append(row)
    return trial
def main():
    trace=[];world=[]
    for name,law in [('E',distribution(0)),('B',B),('D',D)]:
        dp=Solver(risks(law))
        for kind in ['full','roll','last']:
            leaves=tree(dp,method=kind)
            raw=conditional(leaves)
            seen=0;strict=0
            for like,cost,times,bits,act,hi,p in leaves:
                trace.append(dict(prior=name,policy=kind,times=' '.join(map(str,times)),bits=bits,actions=act,
                                  mass=like@law,postEnd=p))
                seen+=law@(like*(np.arange(H+1)<max(times,default=0)))
                strict+=law@(like*hi)
            actual=law@raw
            if kind=='full':assert abs(actual-H+dp.info()[2])<1e-9
            row=dict(prior=name,policy=kind,mean=actual/H,latest=max(max(x[2],default=0) for x in leaves),
                     after=seen,strict=strict,dead=raw[-1]/H,t25=raw[24]/H,n=sum(len(x[2])*(x[0]@law)for x in leaves))
            print(*row.values(),flush=True);world.append(row)
    write('paths',trace);write('exact',world)
    scan=[breakdown(round(t,4))for t in np.linspace(0,1,101)]
    write('scan',scan)
    print('any tail checks',[(r['theta'],round(r['late'],3)) for r in scan if r['late']>1.e-9],flush=True)
    a=[];menu=[]
    for theta in [0,.1,.25,.5,.75,.9,.95,1]:
        rows=solve_menu(theta,a,menu,[0,1,4,16,64,256])
        print('theta',theta,'base',rows[0]['first'],rows[0]['late'],'best',[(k,max(rows,key=lambda x:x['gain'+str(k)])['force'],round(max(x['gain'+str(k)]for x in rows),5))for k in (1,4,16,64,256)],flush=True)
    write('leaves',a);write('menu',menu)
if __name__=='__main__':main()
