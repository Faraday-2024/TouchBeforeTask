"""Score pre-locked decisions, then reveal 64 labels and fit fixed ridge. Paired cluster bootstrap."""
from evaluate import np,N,write,Path,hashlib
from choices import streams,split
from collections import defaultdict
C=768
ident=['conflict','matched','press','assignment']
names=['slip','indent','rebound','work']
def ensure():
    for file in ['probes','vectors','choices','outcomes']:
        for item in Path('results/'+file+'.sha256').read_text().splitlines():
            sig,path=item.split()
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sig,path
    print('inputs verified')
def ridge(train,g,w):
    v=train[:64]-train[:64].mean(0)
    penalty=.01*64
    a=np.linalg.solve(v@v.T+penalty*np.eye(64),w[:64]-w[:64].mean(0))
    return (g[:,0,[1,3]]-g[:,1,[1,3]])@(v.T@a)
def aggregate():
    ensure()
    choice=np.load('results/choice.npz');oldidx=np.load('results/near.npz')
    outcome=np.load('data/outcomes.npz')
    w=outcome['bank'];y=outcome['paired']
    diff=y[:,0]-y[:,1]
    blind=np.concatenate([np.abs(seg[:,:,None,:]-w[None,None,:,:]).mean((1,2))for seg in np.array_split(y,24)])
    bases=defaultdict(list);rowlist=[]
    for k,z in streams():
        m,seed=k.rsplit('_',1)
        tr,g=split(z)
        ids=choice[k].mean(1).astype(float)
        q=oldidx[k]
        assert (q>=0).all() or m=='blank'
        gap=np.abs(y[:,:,None,:]-w[q]).mean(1) if m!='blank' else np.tile(blind[:,None,:],(1,2,1))
        dp=ridge(tr,g,w)
        sign=np.sign(dp)*np.sign(diff[:,None,:])
        regret=.5*(1-sign)*np.abs(diff[:,None,:])
        block=np.concatenate([ids,gap.reshape(2*C,-1),regret.reshape(2*C,-1)],axis=1)
        assert block.shape==(1536,20)
        bases[m].append(block)
        for j,cond in enumerate(['friction','stiffness']):
            i=slice(j*C,(j+1)*C)
            row=dict(method=m,seed=seed,group=cond)
            row.update(dict(zip(ident,ids[i].mean(0))))
            row.update(nearWork=1-gap[i,0,3].mean()/blind[i,3].mean(),skillWork=1-regret[i,0,3].mean()/(abs(diff[i,3]).mean()*.5))
            rowlist.append(row)
    write('seeds',rowlist)
    packed={'uniform':blind,'blind':abs(diff)*.5}
    packed.update({m:np.asarray(a) for m,a in bases.items()})
    np.savez_compressed('results/components.npz',**packed)
def evaluate():
    f=np.load('results/components.npz')
    uniform=f['uniform'];blind=f['blind'];methods=[m for m in f if m not in ['uniform','blind']]
    raw=np.stack([f[m].mean(0) for m in methods])
    inds={m:i for i,m in enumerate(methods)}
    params=np.load('data/keys.npz')['theta']
    matches=[];primary=[];gains=[];physical=[];pairs=[];bins=[]
    for s,title in enumerate(('friction','stiffness')):
        idx=slice(s*C,(s+1)*C)
        x=raw[:,idx,:]
        resample=np.random.default_rng(881311+s).multinomial(C,np.ones(C)/C,10000)/C
        keygap=abs(params[idx,0,s]-params[idx,1,s])/[.76,1350][s]
        def boot(vals):
            return resample@vals.T
        bootid=boot(x[:,:,:4].transpose(0,2,1).reshape(-1,C)).reshape(10000,len(methods),4)
        for j,m in enumerate(methods):
            for t,task in enumerate(ident):
                values=x[j,:,t]
                ci=np.quantile(bootid[:,j,t],[.025,.975])
                seedavg=f[m][:,idx,t].mean(1)
                matches.append(dict(group=title,method=m,task=task,accuracy=values.mean(),low=ci[0],high=ci[1],minSeed=seedavg.min(),maxSeed=seedavg.max()))
            for lo,hi in ((0,.1),(.1,.35),(.35,.65),(.65,1.000001)):
                use=(keygap>=lo)&(keygap<hi)
                bins.append(dict(group=title,method=m,low=lo,high=hi,n=use.sum(),**dict(zip(ident,x[j,use,:4].mean(0)))))
        for ref in ['blank','exact']:
            a,b=inds['future'],inds[ref]
            d=x[a,:,0]-x[b,:,0]
            ci=np.quantile(bootid[:,a,0]-bootid[:,b,0],[.00625,.99375])
            primary.append(dict(group=title,reference=ref,difference=d.mean(),lower=ci[0],upper=ci[1],passed=ci[0]>0))
        for a,b in [('future','exact'),('future','canonical'),('future','reconstruct'),('future','mixedup'),('future','rank'),('horizontal','vertical'),('canonical','exact')]:
            for t,task in enumerate(ident):
                vals=x[inds[a],:,t]-x[inds[b],:,t]
                ci=np.quantile(bootid[:,inds[a],t]-bootid[:,inds[b],t],[.025,.975])
                pairs.append(dict(group=title,metric=task,base=a,other=b,delta=vals.mean(),low=ci[0],high=ci[1]))
        for typ,den0,offset,table in [('neighbor',uniform,4,gains),('decision',blind,12,physical)]:
            for t,task in enumerate(names):
                if typ=='decision' and t not in [s,3]:continue
                den=den0[idx,t];bd=resample@den
                assert (bd>1e-12).all()
                for j,ch in enumerate(['Q','P']):
                    val=x[:,:,offset+4*j+t]
                    gain=1-val.mean(1)/den.mean()
                    draws=1-boot(val)/bd[:,None]
                    limits=np.quantile(draws,[.025,.975],axis=0)
                    for k,m in enumerate(methods):
                        table.append(dict(group=title,method=m,query=ch,task=task,gain=gain[k],low=limits[0,k],high=limits[1,k],error=val[k].mean(),baseline=den.mean()))
                    for a,b in [('future','exact'),('future','canonical'),('future','reconstruct'),('future','mixedup'),('future','rank'),('future','pca8'),('future','raw'),('horizontal','vertical'),('canonical','exact')]:
                        ci=np.quantile(draws[:,inds[a]]-draws[:,inds[b]],[.025,.975])
                        pairs.append(dict(group=title,metric=typ+'_'+ch+'_'+task,base=a,other=b,delta=gain[inds[a]]-gain[inds[b]],low=ci[0],high=ci[1]))
    for key,ls in [('primary',primary),('identity',matches),('contrasts',pairs),('neighbors',gains),('decisions',physical),('strata',bins)]:write(key,ls)
    print('main hypothesis',all(r['passed'] for r in primary))
    for r in primary:print(r)
if __name__=='__main__':aggregate();evaluate()
