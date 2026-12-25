"""The early act can change the device or just its internal meter."""
from common import *
N=512
pairs=64
a,b=calib()
rng=np.random.default_rng(1661101)
W=weights(N,1665101)
def sample(m):
    return rng.integers(0,2,(N,m),dtype=int),rng.random((N,m,2)),rng.random((N,m,2,8))
def draw(s,p):
    # A random member within the pair is assigned the early intervention.
    coin,u,r=s
    first=coin[...,None]==np.arange(2)
    z=u<np.where(first,p[1],p[0])
    counts=(r<np.where(z,a,b)[...,None]).sum(3)
    diff=np.where(first,-counts,counts).sum(2)
    return counts,diff
def evidence(d):
    lambdas=np.array([.1,.25,.5,1.])
    s=lambdas*d[...,None]
    e=np.exp(np.cumsum(s-np.log(np.cosh(s)),axis=1)).mean(2)
    ok=e>=40
    return ok.any(1),np.where(ok.any(1),np.argmax(ok,1)+1,pairs)
for z in range(9):
    for lm in [.1,.25,.5,1.]:
        assert abs((math.exp(lm*z)+math.exp(-lm*z))/(2*math.cosh(lm*z))-1.)<1.e-13
s0=sample(16);s1=sample(pairs);s2=sample(pairs)
U=(.9,.9);P=(.1,.9);L=(.1,.1)
data=[];audit=[];traces={}
for world,actual,reader,ref in [('natural',U,U,U),('repair',P,P,P),('meter',L,P,L),('stuck',L,U,L),('shared',L,P,P)]:
    history=draw(s0,(reader[1],reader[1]))[0][:,:,0]
    y,d=draw(s1,reader); x,r=draw(s2,ref)
    traces[world]=(history,y,x)
    o,no=evidence(d);g,ng=evidence(r)
    net=(actual[1]-actual[0])*.32-.16
    for i in range(N):
        audit.append(dict(world=world,rep=i,history=history[i].sum(),ordinary_alarm=int(o[i]),reference_alarm=int(g[i]),
            ordinary_stop=no[i],reference_stop=ng[i],ordinary_diff=d[i].mean(),reference_diff=r[i].mean()))
    zero=np.zeros(N)
    for method,choose,normal,anchor in [
          ('ordinary',o,no,zero),('reference',g,zero,ng),('screen',o&g,no,o*ng),('both',g,no,ng),
          ('no_action',zero,zero,zero),('always',zero+1,zero,zero)]:
        fee=(normal*(2*1.28+.16)+anchor*(2*2.56+.16))/2048
        regret=np.maximum(net,0.)-choose*net
        for i in range(N):
            data.append(dict(world=world,rep=i,policy=method,act=int(choose[i]),ordinary=normal[i],independent=anchor[i],
                fee=fee[i],regret=regret[i],loss=fee[i]+regret[i]))
for h,y,x in traces.values():assert np.array_equal(h,traces['natural'][0])
for f,t in [('natural','stuck'),('repair','meter'),('repair','shared')]:assert np.array_equal(traces[f][1],traces[t][1])
assert np.array_equal(traces['repair'][2],traces['shared'][2])
assert np.array_equal(traces['stuck'][2],traces['meter'][2])
write('endpoint_observed',audit);write('endpoint',data)
fields=['act','ordinary','independent','fee','regret','loss']
v=pack(data,['world','policy'],fields,N)
out=[]
for method in sorted({k[1]for k in v}):
    v['main',method]=np.mean([v[w,method]for w in ['natural','repair','meter','stuck']],0)
for (world,m),v1 in v.items():
    if m=='screen':continue
    out.append(dict(world=world,other=m,**stats(v1[:,-1]-v[world,'screen'][:,-1],W)))
s=table(v,fields,['world','policy']);write('endpoint_mean',s);write('endpoint_paired',out)
for r in s:
    if r['policy']in ('ordinary','reference','screen')or r['world']=='main':print(r['world'],r['policy'],*[round(r[f],6)for f in fields])
for r in out:
    if r['world']=='main':print(r)

