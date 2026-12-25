"""Paired simulator. Ground truth is private to the environment and scorer."""
import time
import sys
from pathlib import Path
import numpy as np
from active import ROOT,PRICE,save,bank,episodes,pack,outcome
from belief import Model6,NOISE,MISS,Q

T=3072
SCENES=['mix','stable','alternate','noise','both','overlap']
CAL_SEED=610270
TEST_SEED=621670
R=64
CV=32
CONFIG={'value':[1,4,8,16,32,64,128,256,512,1024],
        'info':[.25,.5,1,2,4,8,16,32],
        'random':[0,.001,.0025,.005,.01,.02,.04,.08,.16]}
PRIOR=np.array([.97,.01,.01,.01])
class World:
    def __init__(self,raw,mod,scale,n,seed):
        self.seed=seed
        self.n=n
        obs,ids=episodes(raw,T*n,seed)
        self.obs=pack(obs,mod.bounds,1).reshape(T,n,2,3)
        self.y=outcome(raw,ids,scale,.5).reshape(T,n,2)
        rng=np.random.default_rng(seed+1)
        donor=pack(episodes(raw,60000,seed+2)[0],mod.bounds,1)
        self.bad=np.zeros_like(self.obs[...,1:])
        for j in range(4):
            use=self.obs[...,0]==j
            pool=donor[donor[:,0]==j]
            for k in range(2):
                self.bad[...,k][use]=rng.choice(pool[:,k+1],size=use.sum())
        self.eps=rng.normal(size=self.y.shape)*NOISE
        self.coin=rng.random((T,n))
        self.which=rng.integers(0,2,(T,n))
        self.line=np.zeros((T,n),int)
        for i in range(n):
            for a,label in enumerate(rng.permutation([1,2,4])):
                length=rng.integers(480,781)
                start=128+a*960+rng.integers(0,961-length)
                self.line[start:start+length,i]=label

    def set_scene(self,scene):
        s=self.line.copy()
        if scene=='stable': s[:]=0
        if scene=='alternate': s[s==4]=0
        if scene=='noise': s[s!=4]=0
        if scene=='both': s=np.where((s==1)|(s==2),3,0)
        if scene=='overlap': s=np.where((s==1)|(s==2),s+4,0)
        self.scene=scene
        self.state=s
        self.read=np.where((s[:,:,None,None]&np.array([1,2]))!=0,self.bad,self.obs[...,1:])
        self.feedback=self.y+self.eps*((s&4)!=0)[...,None]
        self.label=np.array([0,1,2,4,3,4,4,4])[s]
        t=np.arange(T)[:,None]
        self.aged=t-np.maximum.accumulate(t*np.vstack([np.ones(self.n,bool),s[1:]!=s[:-1]]),axis=0)>=150

def play(env,m,policies,required=None,diagnose=False,trace=False):
    # Lockstep comparison. The methods only share the environment's random tape.
    n=env.n
    ids=np.tile(np.arange(n),len(policies))
    z=len(ids)
    names=np.repeat([x[0] for x in policies],n)
    par=np.repeat([x[1] for x in policies],n)
    vi=names=='value'
    ig=names=='info'
    random=names=='random'
    fixed=names=='trust'
    clock=names=='periodic'
    force=(names=='same_time')|clock
    chance=random|force
    b=np.tile(PRIOR,(z,1))
    b[fixed]=[1.,0.,0.,0.]
    totals=np.zeros((z,10))
    stats=np.zeros((z,5,7))
    rc=np.arange(z)
    times=np.zeros((T,n),bool)
    log=[]
    for t in range(T):
        mem=env.obs[t,ids,:,0]
        a=m.probe(b,mem)
        pad=(a>2).astype(int)
        k=(a-1)%2
        read=np.where(a>0,env.read[t,ids,pad,k],MISS)
        pick,c=m.choose(b,mem,a,read)
        gain=m.values(b,c)
        utility=np.where(ig[:,None],gain[:,:,1],gain[:,:,0])
        utility[(c>=4)&(c<36),0]=-1.
        utility[c>=36,1]=-1.
        best=utility.argmax(1)
        offer=par*utility[rc,best]
        pay=((vi|ig)&(offer>PRICE))|(random&(env.coin[t,ids]<par))
        if required is not None:
            pay[force]=required[t]
        times[t]=pay[:n]
        toss=np.where(c<4,env.which[t,ids],(c<36).astype(int))
        audit=np.where(chance,toss,best)
        code=mem[rc,pick]
        seen=(a>0)&(pick==pad)
        assert not np.any(seen&pay&(k==audit))
        s=np.where(seen&(k==0),read,MISS)
        p=np.where(seen&(k==1),read,MISS)
        s=np.where(pay&(audit==0),env.read[t,ids,pick,0],s)
        p=np.where(pay&(audit==1),env.read[t,ids,pick,1],p)
        # Free feedback is revealed after all actions. Nothing from the unchosen pad.
        fb=env.feedback[t,ids,pick]
        new=m.learn(b,code,s,p,fb)
        new[fixed]=b[fixed]
        regret=env.y[t,ids,pick]-env.y[t].min(1)[ids]
        loss=regret+PRICE*((a>0).astype(float)+pay)
        totals+=np.column_stack([loss,regret,a>0,pay,pay&(audit==0),pay&(c<4),
                                 (a>0)&(k==0),pay&(c<4)&(audit==0),b[:,1],b[:,2]])
        if diagnose:
            label=env.label[t,ids]
            pred=b.argmax(1)
            aged=env.aged[t,ids]
            stats[rc,label]+=np.column_stack([np.ones(z),aged,(pred==label)&aged,
                ((pred==1)|(pred==2))&aged,pay,pay&(audit==0),pay&(c<4)])
        if trace:
            # First method, every paired sequence. Only observables needed to replay.
            log.append(np.column_stack([mem[:n],a[:n],read[:n],pick[:n],
                np.where(pay[:n],audit[:n],-1),np.where(pay[:n],np.where(audit[:n]==0,s[:n],p[:n]),MISS),
                fb[:n],b[:n],offer[:n]]))
        b=new
    if trace:
        np.save(ROOT/'trace.npy',np.array(log))
    results=[]
    diag=[]
    for i in range(z):
        method,param=policies[i//n]
        l,r,task,paid,slide,free,ts,fs,qs,qp=totals[i]
        key=dict(scene=env.scene,method=method,param=param,rep=int(ids[i]))
        results.append(dict(**key,loss=l/T,regret=r/T,task=int(task),audits=int(paid),slide=int(slide),
                    two_options=int(free),task_slide=int(ts),free_slide=int(fs),p_slide_bad=qs/T,p_press_bad=qp/T))
        if diagnose:
            for j in np.flatnonzero(stats[i,:,0]):
                counts=stats[i,j].astype(int)
                diag.append(dict(**key,state=['healthy','slide','press','noise','unknown'][j],
                    **dict(zip(['steps','aged','correct','sensor_alarm','paid','paid_slide','two_options'],counts))))
    return results,diag,times

def calibrate(m,va,scale):
    env=World(va,m,scale,CV,CAL_SEED)
    env.set_scene('mix')
    grid=[(k,v) for k,seq in CONFIG.items() for v in seq]
    results,_,_=play(env,m,grid)
    save('calibration.csv',results)
    out=[]
    for method in CONFIG:
        scores=[np.mean([r['loss'] for r in results if r['method']==method and r['param']==v])
                           for v in CONFIG[method]]
        out.append(dict(method=method,param=CONFIG[method][np.argmin(scores)],validation=min(scores)))
    save('locked.csv',out)
    print('Locked',out,flush=True)

def test(m,te,scale):
    import csv
    with open(ROOT/'locked.csv') as f:
        methods=[(r['method'],float(r['param'])) for r in csv.DictReader(f)]
    assert methods[0][0]=='value'
    env=World(te,m,scale,R,TEST_SEED)
    results=[]
    diag=[]
    schedule=[]
    for scene in SCENES:
        env.set_scene(scene)
        a,d,when=play(env,m,methods+[('passive',0),('trust',0)],diagnose=True,trace=(scene=='mix'))
        total=when.sum(0)
        periodic=np.diff(np.arange(T+1)[:,None]*total//T,axis=0)>0
        req=np.column_stack([when,periodic])
        x,y,when2=play(env,m,[('same_time',0),('periodic',0)],required=req,diagnose=True)
        assert np.array_equal(when,when2)
        results+=a+x
        diag+=d+y
        schedule.append(np.stack([when,periodic]))
        print(scene,[(r['method'],round(np.mean([j['loss'] for j in a+x if j['method']==r['method']]),6))
                     for r in (a+x)[::R]],flush=True)
    save('episodes.csv',results)
    save('diagnosis.csv',diag)
    np.save(ROOT/'schedules.npy',np.array(schedule))
    np.save(ROOT/'timeline.npy',env.line)

if __name__=='__main__':
    t=time.time()
    tr,va,te,scale=bank()
    model=Model6(tr,scale)
    step=sys.argv[1] if len(sys.argv)>1 else 'all'
    if step in ('calibrate','all'): calibrate(model,va,scale)
    if step in ('test','all'): test(model,te,scale)
    print('seconds',time.time()-t)
