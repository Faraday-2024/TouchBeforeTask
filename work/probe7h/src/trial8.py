"""Create new worlds and evaluate three matched continuations from each decision point."""
from agent8 import *
import copy,os

def make_world(raw,lib,scale,seed,cases,per):
    world=World(raw,lib.m,scale,per*len(cases),seed)
    views=[]
    world.set_scene('stable')
    for i,c in enumerate(cases):
        sl=slice(i*per,(i+1)*per)
        w=copy.copy(world)
        w.seed=seed+11+i*19
        w.n=per
        for f in ['obs','bad','y','eps','line']:
            setattr(w,f,getattr(world,f)[:,sl])
        ev=scene(w,lib.m,c)
        world.read[:,sl]=w.read
        world.feedback[:,sl]=w.feedback
        views.append((c,sl,w,ev))
    return world,views

def replay(tab,w,h,records):
    # h is the exploration path. Choice and initial signal have already been observed.
    at,j,k,chosen,x,b,belief,dist,code,first=records
    n=len(j)
    assert (at+H<=len(h)).all()
    a=Joint(tab,['joint']*3,n,gate(),shadows=False)
    u=np.arange(n)
    check=chosen*n+u
    r=np.arange(3*n)
    arms=np.repeat(np.arange(3),n)
    js=np.tile(j,3)
    ks=np.tile(k,3)
    t=np.tile(at,3)
    initial_pick=h[at,j,1]
    np.testing.assert_array_equal(w.obs[at,j,initial_pick,0],code)
    np.testing.assert_array_equal(h[at,j,13],chosen)
    for base,prev in [(a.b,b),(a.h,belief),(a.dist,dist)]:base[:]=np.tile(prev,(3,1))
    a.code=np.tile(code,3)
    a.c=a.code.copy()
    a.first=np.tile(first,3)
    # Restore the previous review marker, normally set by the shared first review.
    prob=a.h[:,1:3]+a.h[:,4:6]
    a.previous=np.where(prob.max(1)>.5,prob.argmax(1),-1)
    a.stage=3
    a.audit=np.where(arms==1,ks,-1)
    pick=np.tile(initial_pick,3)
    y=np.full(len(js),MISS,int)
    use=arms==1
    y[use]=w.read[t[use],js[use],pick[use],ks[use]]
    a.observe(y,w.feedback[t,js,pick])
    # At decision t=0 the new check is the only possible selected-object review.
    np.testing.assert_array_equal(h[at,j,2],a.audit[check])
    common=w.y[at,j,initial_pick]-w.y[at,j].min(1)+PRICE*(h[at,j,0]>0)
    cost=np.tile(common,3)+PRICE*use
    fee=PRICE*(np.tile((h[at,j,0]>0).astype(int),3)+use)
    daily=np.zeros(3*n,int)
    changed=np.zeros(3*n,int)
    lag=np.where(arms==1,0,-1)
    first_daily=np.full(3*n,H,int)
    for step in range(1,H):
        now=t+step
        act=a.request(w.obs[now,js,:,0])
        x0=np.full(3*n,MISS,int)
        v=act>0
        x0[v]=w.read[now[v],js[v],(act[v]>2).astype(int),(act[v]-1)%2]
        pick=a.select(x0)
        audit,buy=a.review()
        late=(arms==2)&(lag<0)&(step>D)&(audit<0)&(a.c<4)&tab.lib.high[ks,a.code]
        lag[late]=step
        audit[late]=ks[late]
        y=np.full(3*n,MISS,int)
        v=audit>=0
        y[v]=w.read[now[v],js[v],pick[v],audit[v]]
        direct=(a.c>=4)&((act-1)%2==ks)
        first_daily=np.where(direct,np.minimum(first_daily,step),first_daily)
        if step<=64:daily+=direct
        changed+=pick!=np.tile(pick[:n],3)
        bill=PRICE*((act>0).astype(int)+v)
        fee+=bill
        cost+=w.y[now,js,pick]-w.y[now,js].min(1)+bill
        # Check all the actions on the path actually selected at this opportunity.
        obs=h[at+step,j]
        log=np.column_stack([act[check],pick[check],audit[check],buy[check],late[check],a.reverse[check],x0[check]])
        if not np.array_equal(obs[:,[0,1,2,3,4,7,8]],log):raise AssertionError(('path mismatch',step))
        a.observe(y,w.feedback[now,js,pick])
    s=at[None,:]+np.arange(H)[:,None]
    observed=h[s,j]
    actual=w.y[s,j,observed[...,1]]-w.y[s,j].min(2)+PRICE*((observed[...,0]>0).astype(int)+(observed[...,2]>=0))
    np.testing.assert_allclose(cost[check],actual.sum(0),atol=1e-10,rtol=0)
    out={f:x[:,i] for i,f in enumerate(FULL)}
    out.update(at=at,action=chosen,return64=(first_daily[:n]<=64).astype(int),lag=first_daily[:n],
               gain_now=cost[:n]-cost[n:2*n],gain_later=cost[:n]-cost[2*n:])
    for name,v in [('cost',cost),('fee',fee),('daily',daily),('changed',changed),('paid_at',lag)]:
        for key,chunk in zip(CHOICES,np.split(v,3)):out[key+'_'+name]=chunk
    return out

def sample(tab,raw,scale,cases,seed,per,offset,pols,models):
    w,views=make_world(raw,tab.lib,scale,seed,cases,per)
    log,records=roll(tab,w.obs[...,0],w.read,w.feedback,pols,models,seed)
    h=log[:,pols.index('random')]
    out=[]
    windows=[]
    for c,sl,v,ev in views:
        trace=log[:,:,sl,:13]
        rows=evaluate(v,tab.lib.m,c,ev,trace,pols)
        for row in rows:
            a=log[:,pols.index(row['policy']),row['rep']+sl.start]
            row['rep']+=offset
            row['plan']=int((a[:,13]>=0).sum())
            row['immediate']=int((a[:,13]==1).sum())
            row['delayed']=int((a[:,13]==2).sum())
            row['incomplete']=int((a[T-H+1:,13]>=0).sum())
            if row['policy'] in BLOCK:
                assert row['immediate']<=row['add']<=row['immediate']+row['delayed']
                ticks=np.flatnonzero(a[:,13]>=0)
                assert (np.diff(ticks)>=H).all()
        out.extend(rows)
    r=np.flatnonzero(records[0]+H<=T)
    print(stamp(),seed,len(r),'complete decision windows',flush=True)
    for start in range(0,len(r),192):
        part=[x[r[start:start+192]] for x in records]
        data=replay(tab,w,h,part)
        for i,j in enumerate(part[1]):
            row=dict(case=cases[j//per],rep=int(offset+j%per))
            row.update({f:float(v[i]) if v.dtype.kind=='f' else int(v[i]) for f,v in data.items()})
            windows.append(row)
    assert len(windows)==sum(z['plan']-z['incomplete'] for z in out if z['policy']=='random')
    print(stamp(),seed,'matched actions and bills',flush=True)
    return out,windows

def array(rows,names):
    return np.array([[float(r[f]) for f in names] for r in rows])
def learn(rows):
    y=array(rows,NAMES)
    models={}
    coefs=[]
    for method,features0 in [('count',SHORT),('value',FULL)]:
        model=train(array(rows,features0),y)
        models[method]=model
        coefs.extend(dict(policy=method,feature=f,**{key:x for key,x in zip(NAMES,line)}) for f,line in zip(['intercept']+features0,model))
    return models,coefs

def main():
    assert not Path('results/train.csv').exists()
    lib,va,te,scale=load()
    tab=Tables(lib)
    rows=[]
    for i,seed in enumerate(TRAIN):
        _,z=sample(tab,va,scale,BASE,seed,16,16*i,['random'],None)
        rows+=z
    save('train',rows)
    models,coef=learn(rows)
    save('models',coef)
    print(stamp(),len(rows),'fit observations, model frozen',flush=True)
    data=[]
    ztest=[]
    for i,seed in enumerate(TEST):
        d,z=sample(tab,te,scale,BASE+EXTRA,seed,8,8*i,ARMS,models)
        data+=d
        ztest+=z
    save('test',ztest)
    save('series',data)
    print(stamp(),len(data),'trajectories and',len(ztest),'test windows',flush=True)
if __name__=='__main__':execute('trial8',main)

