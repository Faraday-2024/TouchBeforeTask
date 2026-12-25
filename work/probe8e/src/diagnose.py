"""Post-result diagnostics. All fitting uses only source entries or the declared prefix."""
from readout import *
from summarize import reduce
def coefficient(h,y,axis=None):
    v=(h*y).sum(axis=axis)
    d=(h*h).sum(axis=axis)
    return np.clip(np.divide(v,d,out=np.zeros_like(v),where=d>1e-15),0,1)
def main():
    _,a,y,t=meta()
    total=load()[:,16:].sum(2,dtype='d')
    b=total.reshape(300,16,8).mean(2)
    base=b[:,:8].mean(1,keepdims=True)
    obs=b[:,:8]-base
    goal=b[:,8:]-base
    with np.load('results/codes.npz')as z,np.load('results/heads.npz')as h:
        rows=[];trial=[];grid=[]
        for g,s,q in groups(a,y,t):
            if g['case']=='both':continue
            f=g['fold']
            rid=np.random.default_rng(881+37*f+g['action'])
            seq=rid.permutation(26);swap=np.arange(26);swap[seq]=np.roll(seq,1)
            shuffled=np.take_along_axis(obs[q],rid.random((30,8)).argsort(1),axis=1)
            truth=goal[q]
            ref=(truth[4:]**2).mean()
            avg=goal[s].mean(0,keepdims=True).repeat(30,axis=0)
            prev=obs[s].mean(0,keepdims=True).repeat(30,axis=0)
            ridge=predict(b[:,:8],goal,s,q)
            seed=0
            def add(name,estimate,wt=1.,labels=0,pick=-1,save=True):
                e=np.broadcast_to(estimate,(26,8))
                d=np.mean((e-truth[4:])**2,1)
                w=np.broadcast_to(wt,(26,))
                assert np.isfinite(d).all()
                rows.append(dict(**g,seed=seed,method=name,labels=labels,pick=pick,mse=d.mean(),ref=ref,ratio=d.mean()/ref,weight=w.mean()))
                if save:
                    trial.append((g['fold'],g['action'],seed,name,q[4:].tolist(),w.tolist(),d.tolist()))
            add('carry',0.,0.)
            add('source_prior',avg[4:])
            add('ridge',ridge[4:])
            for count in [1,4]:
                add('fresh'+str(count),truth[:count].mean(0),0.,count)
                w=coefficient(avg[:count],truth[:count])
                add('prior_gate'+str(count),w*avg[4:],w,count)
            E=obs[q]
            wp=coefficient(prev,E,1)[4:]
            add('prior_self',wp[:,None]*avg[4:],wp)
            for seed in SEEDS:
                key=datakey(f,'residual',seed)
                o=h[key].astype('d')
                p=o[q]
                code=z[key].astype('d')
                r=predict(code,obs,s,q)
                add('memory',p[4:])
                add('source_average_pred',o[s].mean(0))
                add('wrong_record',p[4:][swap])
                for name,v in [('self',coefficient(r,E,1)[4:]),('template_self',wp),('time_shuf',coefficient(r,shuffled,1)[4:])]:
                    add(name,v[:,None]*p[4:],v)
                for count in [1,4]:
                    w=coefficient(p[:count],truth[:count])
                    add('gate'+str(count),w*p[4:],w,count)
                    add('bias'+str(count),p[4:]+(truth[:count]-p[:count]).mean(0),1.,count)
                energies=np.sum(p[:4]**2,axis=1)
                pick=int(energies.argmax())
                losses=[]
                for j in range(4):
                    w=coefficient(p[j],truth[j])
                    err=np.mean((w*p[4:]-truth[4:])**2)
                    losses.append(err)
                    grid.append(dict(**g,seed=seed,which=j,energy=energies[j],picked=int(j==pick),weight=w,mse=err,ratio=err/ref))
                    if j==pick:add('buy',w*p[4:],w,1,pick)
                rows.append(dict(**g,seed=seed,method='uniform',labels=1,pick=-1,mse=np.mean(losses),ref=ref,ratio=np.mean(losses)/ref,weight=np.mean(coefficient(p[:4],truth[:4],1))))
    write('results/diag.csv',rows);write('results/selection.csv',grid)
    reduced=reduce(rows,['content','action','case','method','labels'],['ratio','mse','ref','weight'])
    write('results/diag_blocks.csv',reduced)
    agg=reduce(reduced,['case','method','labels'],['ratio','mse','ref','weight'])
    write('results/diag_summary.csv',agg)
    np.savez_compressed('results/trajectory.npz',ids=np.array([r[:4]for r in trial]),index=[r[4]for r in trial],weight=[r[5]for r in trial],mse=[r[6]for r in trial])
    for key in dict.fromkeys(r['method']for r in agg):
        a,b=[next(r for r in agg if r['case']==case and r['method']==key)for case in ['same','new']]
        print(key,round(a['ratio'],4),round(b['ratio'],4),round((a['ratio']+b['ratio'])/2,4),round(a['weight'],4),round(b['weight'],4))
if __name__=='__main__':main()
