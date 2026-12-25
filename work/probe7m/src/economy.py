"""Deployment-cost continuation experiments. Training fits never see the held-out setting mix."""
from analysis13 import *
import itertools
TRAIN=MAIN+['null']
TEST=TRAIN+['mid','xor','both','harm','natural']
AGENTS=['side','scycle','sfocus','active','focus','cycle']
BUDGET=np.arange(0,FOLLOW+1,32)
HORIZONS=[4096,1024]
def world(seed,n,train,cases=None):
    w=World(seed,n,cases if cases is not None else TRAIN if train else TEST)
    if train:
        w.hold=np.broadcast_to(bits(256,8),(w.m,256,8))
    else:
        w.d[w.kind=='mid']=.23
    w.changes=np.stack([w.effects(w.hold[:,j]) for j in range(w.hold.shape[1])],axis=1)
    p=w.changes+BASE[None,None,:,None]
    w.opt=np.minimum(p[:,:,:2,2],p[:,:,2:,2]+PRICE)
    return w
def features(z,side,counters):
    c,j,b,delta,conf=z.top()
    i=z.i;pr=z.p[i,c,j,b]
    mass=PRIOR[2]**(1 if side else 3)
    adjusted=(z.bf-mass)/(1-mass)
    assert adjusted.min()>-1.e-10
    changed=pr[:,:,2]
    sure=np.maximum.reduce([pr[:,:,:2].sum(2),pr[:,:,3:].sum(2),changed])
    sure=(sure[:,2] if side else sure.min(1))
    done=(adjusted<.05)|((conf>.95)&(sure>.9))
    w=z.w/(1.+z.bf[:,None,None,None])
    # Probability and amount by which acting can be better in the affected subgroup.
    step=z.p[...,2,:]
    utility=np.maximum(0.,np.array([1,1,-1,-1])[:,None]*BINS-PRICE)
    plus=(step*utility[None,:,None,None,:]).sum(-1)
    near=(step*(utility>0)[None,:,None,None,:]).sum(-1)
    chance=(w*near).sum((1,2,3))
    ceiling=.25*(w*plus).sum((1,2,3))
    minprob=1/(1+z.bf)
    # Current action and response uncertainty depend on the posterior, never on outcome labels.
    values=[np.log1p(z.bf),np.log(z.maxbf),minprob,conf,sure,(w*w).sum((1,2,3)),
        chance,ceiling,ceiling**2,conf*chance,conf*ceiling,np.abs(chance-.5),chance**2,
        np.maximum(0,chance-.5),c%2,c>=2,counters[:,0]/256.,counters[:,1]/256.,counters[:,2]/256.]
    for k in range(3):
        values.extend([delta[:,k],np.abs(delta[:,k]),changed[:,k],
            conf*delta[:,k],np.minimum(0.,delta[:,k]),pr[:,k]@(BINS**2)-delta[:,k]**2])
    return np.column_stack(values),done
def side_target(z,x,random):
    score=z.information(x)[:,:,:,2].reshape(z.m,36)
    h=(score+random*1.e-14).argmax(1)
    return h//9,np.full(z.m,2),h%9
def run_block(w,a,original,mate):
    side=a.startswith('s')
    z=Search(w.m) if side else deepcopy(original)
    rng=np.random.default_rng(w.seed+709)
    counters=np.zeros((w.m,3))
    feats=[]; stop=[]; risk=[]; mse=[]; calls=[]
    for t in range(FOLLOW+1):
        if t%32==0:
            f,d=features(z,side,counters)
            feats.append(f);stop.append(d)
            # Score only. No objective or future configurations enter the controller.
            mm,cost,take=w.evaluate(z.predict(w.hold))
            risk.append(cost); mse.append(mm);calls.append(take)
        if t==FOLLOW:break
        x=w.offer(PILOT+t)
        if a=='side':
            c,r,flip=side_target(z,x,rng.random((w.n,36))[w.ids])
        elif a=='scycle':
            c=(w.ids+t)%4
            r=np.full(w.m,2)
            flip=rng.integers(8,size=w.n)[w.ids]
        elif a=='sfocus':
            c,j,b=z.top()[:3]
            r=np.full(w.m,2)
            flip=forced(c,j,b,x,mate)
        else:
            c,r,flip=target(z,a,t,x,mate,rng,w,None)
        new=flipped(x,flip)
        y=w.observe(t+PILOT,new,c,r)
        z.update(t+PILOT,new,c,r,y)
        counters[w.i,r]+=1
    return tuple(map(np.asarray,(feats,stop,risk,mse,calls)))
def draw(train):
    items={a:[] for a in AGENTS}
    for i in range(3 if train else 4):
        w=world((1440101 if train else 1450101)+1000*i,32,train)
        z,_,mate=init(w)
        for a in AGENTS:items[a].append(run_block(w,a,z,mate))
        log('independent block',i,'training',train)
    return {a:tuple(np.concatenate(s,1) for s in zip(*items[a],strict=True)) for a in AGENTS}
def fit(x,y):
    mean=x.mean(0);s=x.std(0);s[s<1.e-9]=1.
    z=(x-mean)/s
    beta=np.linalg.solve(z.T@z+.03*len(x)*np.eye(x.shape[1]),z.T@(y-y.mean()))/s
    return np.r_[y.mean()-mean@beta,beta]
def decide_continue(x,b):
    return x@b[1:]+b[0]>1.e-12
def train_rules(data):
    models=[];fixed=[]
    for a,(features_,_,loss,_,_) in data.items():
        for h in HORIZONS:
            total=loss+PRICE*BUDGET[:,None]/h
            fixed.append(dict(policy=a,h=h,index=int(total.mean(1).argmin()),value=total.mean(1).min()))
            after=total[-1]
            for t in range(len(BUDGET)-2,-1,-1):
                x=features_[t]
                beta=fit(x,total[t]-after)
                models.append(dict(policy=a,h=h,idx=t,**{'w'+str(j):v for j,v in enumerate(beta)}))
                after=np.where(decide_continue(x,beta),after,total[t])
    return models,fixed
def choice_rules(name,feats,done,models,h):
    idx=np.full(feats.shape[1],len(BUDGET)-1)
    sure=idx.copy()
    for t in reversed(range(len(BUDGET)-1)):
        v=next(z for z in models if z['policy']==name and int(z['h'])==h and int(z['idx'])==t)
        take=decide_continue(feats[t],np.array([float(v['w'+str(j)]) for j in range(feats.shape[2]+1)]))
        idx[~take]=t
        if t>0:sure[done[t]]=t
    return idx,sure
def evaluate_agents(data,models,fixed,arms=AGENTS,cases=TEST):
    out=[]
    for a in arms:
        feats,done,risk,mm,take=data[a]
        num=risk.shape[1];ii=np.arange(num)
        for h in HORIZONS:
            learned,sure=choice_rules(a,feats,done,models,h)
            ix=int(next(r for r in fixed if int(r['h'])==h and r['policy']==a)['index'])
            codes={str(b):np.full(num,j) for j,b in enumerate(BUDGET)}
            codes.update(learn=learned,confidence=sure,chosen=np.full(num,ix))
            for tag,which in codes.items():
                index=(which,ii)
                cost=risk[index]+PRICE*BUDGET[which]/h
                for k in ii:
                    out.append(dict(case=cases[(k//32)%len(cases)],policy=a,stop=tag,h=h,
                        rep=k%32+32*(k//(32*len(cases))),spent=BUDGET[which[k]],loss=cost[k],
                        regret=risk[which[k],k],mse=mm[which[k],k],act=take[which[k],k]))
    return out
def do_train(check):
    co,fx=train_rules(draw(True))
    table('continuation',co,check);table('fixed_cost',fx,check)
def do_test(check):
    data=draw(False)
    result=evaluate_agents(data,rows('continuation'),rows('fixed_cost'))
    table('deployment',result,check)
if __name__=='__main__':
    if '--train' in sys.argv:once('fit',do_train)
    else:once('deploy',do_test)

