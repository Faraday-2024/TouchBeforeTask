"""Extra study. How should a hypothesis about a speed change carry the present state?"""
from prefix import *
MODES=['score','keep','fade','joint','half','update']
SCENARIOS=MAIN+['multi','stable','perm']
SEEDS2=[1165109,1166109]
class Adaptive(Twin):
    def __init__(self,tab,n):
        super().__init__(tab,n,MODES)
        self.new=np.flatnonzero(np.isin(self.p,['joint','half','update']))
        self.updated=np.flatnonzero(self.p=='update')
        self.fixed[self.p=='joint']=1.
        self.fixed[self.p=='half']=.5
        # Preserve the first model and the existing update for score / keep / fade.
        ix,amt=self.engine.flatten[0]
        self.engine.flatten=[(ix[~np.isin(ix-self.n,self.new)],amt)]
    def advance(self,c,s,p,y):
        old=self.score[self.updated].copy()
        p0,p1=super().advance(c,s,p,y)
        self.score[self.updated]+=old/512.
        # The right expert now jointly transfers rate and condition. For each source,
        # its probability of entering the opposite rate is 1/1024 per step.
        u=self.n+self.new
        z=self.engine.dist[u,5:].reshape(-1,2,2,4)
        changed=(1-1/1024)*z+z[:,::-1]/1024
        self.engine.dist[u,5:]=changed.reshape(len(u),16)
        return p0,p1
class Ideal:
    def __init__(self,n):
        self.mat,self.diff,st,idx,self.fixed,self.alt=lattice()
        self.prob=np.tile(st,(n,1))
        self.state=idx
    def observe(self,t,mask,truth):
        if t:
            trans=self.mat+self.diff/(1793-t) if 1024<=t<=1792 else self.mat
            self.prob=self.prob@trans
        ok=np.ones(self.prob.shape,bool)
        for k in range(2):ok&=~mask[:,k,None]|((self.state[None,:]==k+1)==truth[:,k,None])
        self.prob*=ok
        assert (self.prob.sum(1)>0).all()
        self.prob/=self.prob.sum(1,keepdims=True)
    def posterior(self):return self.prob@self.alt
def trial(tab,mem,read,y):
    n=mem.shape[1]
    z=Adaptive(tab,n)
    sc=Schedule(z,None)
    r=z.ix
    ids=r%n
    traj=np.empty((T,len(r),6),np.int8)
    fc=np.empty((T,len(r),2),np.float32)
    peak=np.zeros(len(r))
    end=np.zeros((len(r),2))
    first=np.zeros(len(r),int)
    for t in range(T):
        a,pick,c,x,rev,eligible=choose(z,mem[t,ids],read[t],ids)
        fc[t]=z.q[:,4:6]
        peak=np.maximum(peak,z.q[:,6])
        if t>=T-512:
            end[:,0]+=z.w/512
            end[:,1]+=ratio(z.q[:,6],z.q[:,7])/512
        req,anchor,due=sc.assign(z,t,c,eligible,False)
        req[due]=sc.target[due]
        first+=anchor
        extra=shutter(read[t],ids,pick,req)
        s,p=direct(a,pick,x,req,extra)
        value=y[t,ids,pick]
        sc.observe(z,c,s,p,value)
        z.advance(c,s,p,value)
        traj[t]=np.column_stack([a,pick,req,rev,x,extra])
    np.testing.assert_allclose(z.engine.dist.sum(1),1.,rtol=0,atol=1e-10)
    return (traj.reshape(T,len(MODES),n,6),fc.reshape(T,len(MODES),n,2),
       np.column_stack([peak,*end.T,first]).reshape(len(MODES),n,4))
def diagnose(tab,mem,y,state,traj,n,off):
    length=n*4
    j=np.arange(length)
    monitor=Observer(tab,length)
    sparse=Ideal(length)
    allstate=Ideal(length)
    selected=np.zeros(length,int)
    for t in range(T):
        a,pick,req,rev,x,extra=traj[t,:length].T
        code=mem[t,j,pick]
        s,p=direct(a,pick,x,req,extra)
        q=monitor.observe(t,code,s,p,y[t,j,pick])
        mask=np.column_stack([s!=MISS,p!=MISS])
        selected+=mask[np.arange(length),j%2]
        actual=state[t,:length]
        sparse.observe(t,mask,actual)
        allstate.observe(t,np.ones_like(mask),actual)
    out=[]
    for tag,w in [('observed',q),('ideal',sparse.posterior()),('all',allstate.posterior())]:
        for i,c in enumerate(MAIN):
            sl=slice(n*i,n*(i+1))
            true=c in ['fs','sf']
            val=w[sl]
            d=dict(p_change=val,accuracy=half(val if true else 1-val),brier=(val-int(true))**2,matching=selected[sl])
            out.extend(record(d,c,tag,off))
    return out
def collect(tab,raw,scale,seed,n,off):
    mem,read,y,state,at=build(tab,raw,scale,n,seed,SCENARIOS)
    path,fc,bel=trial(tab,mem,read,y)
    for j in [0,2*n]:
        sub=j+np.arange(n)
        pre=np.arange(T)[:,None]<at[sub]
        for i in range(len(MODES)):
            np.testing.assert_array_equal(path[:,i,sub][pre],path[:,i,sub+n][pre])
            np.testing.assert_array_equal(fc[:,i,sub][pre],fc[:,i,sub+n][pre])
    scores=score(path,tab,mem,read,y,state,n,off,MODES,SCENARIOS)
    tick=np.arange(T)[:,None]
    r=np.arange(mem.shape[1])
    for i,a in enumerate(MODES):
        err=((fc[:-32,i].astype(float)-state[32:])**2).sum(2)
        valid=tick[:-32]>=at
        future=(err*valid).sum(0)/valid.sum(0)
        brier=err.mean(0)
        for j in range(len(r)):
            row=scores[i*len(r)+j]
            peak,wt,speed,count=bel[i,j]
            case=row['case']
            target=(case in ['fs','ss']) if case in MAIN else j%2==0
            row.update(future=future[j],brier=brier[j],speed=speed,
                right=int((speed-.5)*(1 if target else -1)>0) if case in MAIN+['multi'] else -1,
                wt=wt,report=int(peak>.9),first=int(count))
    print(clock(),seed,'independent joint rate experiment',len(scores),'trajectories',flush=True)
    observed=diagnose(tab,mem,y,state,path[:,0],n,off)
    return scores,observed
def aggregate_new(series,access,check):
    w=weights(N,1167901)
    summaries=[]
    tests=[]
    for name,trace,arms,cases,keys in [
      ('motion',series,MODES,SCENARIOS,'loss regret fee task review brier future report speed right first anymis wt'),
      ('access',access,['observed','ideal','all'],MAIN,'p_change accuracy brier matching')]:
        data=index(trace,arms,N,cases)
        if name=='motion':
            for r in trace:
                assert abs(r['loss']-r['regret']-PRICE*(r['task']+r['review'])/T)<1.e-10
        for group,cs in [('main',MAIN),('same',['ff','ss']),('swap',['fs','sf']),('static',['stable','perm']),('multi',['multi']),('stable',['stable']),('perm',['perm'])]:
            if not set(cs)<=set(cases):continue
            values={}
            for a in arms:
                v=values[a]={k:np.mean([data[c,a][k] for c in cs],axis=0) for k in keys.split() if
                   all(data[c,a][k].min()>=0 for c in cs)}
                summaries.append(dict(study=name,group=group,policy=a,**{k:v[k].mean() if k in v else '' for k in keys.split()}))
            if name=='motion':
                pairs=[('update',x) for x in arms if x!='update']+[('joint','fade'),('joint','keep')]
            else:pairs=[('ideal','observed'),('all','ideal'),('all','observed')]
            for a,b in pairs:
                for k in values[a]:
                    x=(values[b][k]-values[a][k])*(-1 if k in ['right','accuracy'] else 1)
                    tests.append(dict(study=name,group=group,policy=a,ref=b,metric=k,**ci(x,w)))
    for tag in ['motion','access']:
        table(tag+'_summary',[r for r in summaries if r['study']==tag],check,'diagnostics')
    table('joint_paired',tests,check,'diagnostics')
def main():
    verify='--verify' in sys.argv
    if not verify:assert not Path('diagnostics/motion.csv').exists()
    lib,_,raw,scale=load()
    tab=Tables(lib)
    outcomes=[];access=[]
    for i,seed in enumerate(SEEDS2):
        d,b=collect(tab,raw,scale,seed,48,i*48)
        outcomes+=d;access+=b
    table('motion',outcomes,verify,'diagnostics')
    table('access',access,verify,'diagnostics')
    aggregate_new(outcomes,access,verify)
if __name__=='__main__':run_once('joint',main)
