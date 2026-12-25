"""Secondary reserved configurations. No training or tuning with reserve records."""
from shared import *
from train import Encoder,MODELS,SEEDS
import torch,time
from decide import lin,penalty
def simple(x,mu,sd):
    h=x.reshape(len(x),-1);s=h[:192]
    z=(h-s.mean(0))/s.std(0).clip(1e-8)
    basis=np.linalg.svd(z[:192],full_matrices=False)[2]
    a=np.linalg.norm(x[:,:,:3],axis=2);b=np.linalg.norm(x[:,:,3:],axis=2)
    def moments(v):return [v.mean(1),v.std(1),v.max(1),np.sqrt(np.mean(np.diff(v)**2,1))]
    dif=np.diff((x-mu)/sd,axis=1)
    energy=np.column_stack([np.sqrt((dif**2).mean(1)),np.sqrt((dif**2).mean((1,2))),np.linalg.norm(dif,axis=2).max(1)])
    return dict(pca=z@basis[:8].T,bins=a.reshape(len(x),8,8).mean(2),stats=np.stack(moments(a)+moments(b),1),blank=np.zeros((len(x),8)),wide=z,energy=energy)
def loadhold():
    m=read('data/hold.csv')
    with np.load('data/hold.npz',allow_pickle=False)as a:
        w=a['wrench']
    assert len(m)==112 and len({r['sha256']for r in m+meta()[0]})==592
    for i,row in enumerate(m):assert hashlib.sha256(w[i].tobytes()).hexdigest()==row['wsha']
    ids={(r['surface'],int(r['mass']),r['dyn'],r['action']):int(r['id'])for r in m}
    cond=sorted({key[:3] for key in ids})
    surface=np.array([t[0]for t in cond])
    assert sorted([sum(surface==k)for k in set(surface)])==[4,8,16]
    def order(action):return np.array([ids[(*k,action)]for k in cond])
    return w,order,surface
def main():
    torch.set_num_threads(2)
    w,_=data();h,order,surface=loadhold()
    with np.load('results/codes.npz')as z,np.load('results/ctrl_codes.npz')as k:
        train={n:v.astype('d')for u in (z,k)for n,v in u.items()}
    def peaks(x):return np.stack([np.linalg.norm(x[:,:,j:j+3],axis=2).max(1)for j in [0,3]],1)
    # Finish writing all unseen probe representations before assigning the outcomes.
    archived={};source={};keys=[];records=[]
    for g,tr,te,r,q in paired():
        f=g['fold']
        idx=np.stack([order(g['probe0']),order(g['probe1'])],1).flatten()
        old=torch.load(f'results/state{f}.pt',map_location='cpu',weights_only=True)
        old.update(torch.load(f'results/ctrl{f}.pt',map_location='cpu',weights_only=True))
        mu=old['mean'].numpy();sd=old['scale'].numpy()
        x=h[idx,:64]
        clean=w[tr.flatten(),:64];np.testing.assert_allclose(mu,clean.mean((0,1)))
        sig=torch.tensor(((x-mu)/sd).transpose(0,2,1).copy(),dtype=torch.float32)
        source_x=torch.tensor(((clean-mu)/sd).transpose(0,2,1).copy(),dtype=torch.float32)
        for method in [*MODELS,'rank_shuf']:
            for seed in SEEDS:
                model=Encoder().eval()
                key=f'{f}.{method}.{seed}';model.load_state_dict(old[key]['enc'])
                with torch.inference_mode():
                    z=model(sig).numpy()
                    ref=model(source_x).numpy()
                assert np.linalg.norm(ref-train[key][:192])/max(np.linalg.norm(ref),1e-8)<.002
                archived[key]=z
                source[key]=train[key][:192]
        for name,v in simple(np.r_[clean,x],mu,sd).items():
            key=f'{f}.{name}.0';source[key]=v[:192];archived[key]=v[192:]
        archived[f'idx_{f}']=idx
    np.savez_compressed('results/hold_codes.npz',**archived)
    A=peaks(w);B=peaks(h);prediction=[]
    for g,tr,te,r,q in paired():
        f=g['fold']
        delta=A[r[:,0]]-A[r[:,1]]
        unit=abs(delta).mean(0)
        carry=(B[order(g['option0'])]-B[order(g['option1'])])/unit
        for key,v in source.items():
            if int(key.split('.')[0])!=f:continue
            _,method,seed=key.split('.')
            for probe in (0,1):
                reg=lin(v[probe::2],delta,1.)
                pred=reg(archived[key][probe::2])/unit
                prediction.append(pred)
                keys.append(dict(**g,method=method,seed=int(seed),first=probe))
                for s in sorted(set(surface)):
                    choose=surface==s;n=int(choose.sum())
                    a=carry[choose];b=pred[choose]
                    regret=penalty(a,b)
                    wrong=penalty(a[:,None,:],b[None,:,:])[~np.eye(n,dtype=bool)]
                    for j,task in enumerate(['first3','last3']):
                        records.append(dict(**keys[-1],held=s,count=n,task=task,cost=regret[:,j].mean(),
                                             mismatch=wrong[:,j].mean(),mean_gap=abs(a[:,j]).mean(),wrong=np.mean(regret[:,j]>0)))
    save('results/hold_detail.csv',records);save('results/hold_index.csv',keys)
    np.savez_compressed('results/hold_predictions.npz',values=prediction)
    small=aggregate(records,['method','task','held','count'],['cost','mismatch','mean_gap','wrong'])
    save('results/hold_surface.csv',small)
    stats=aggregate(small,['method','task'],['cost','mismatch','mean_gap','wrong'])
    for r in stats:
        tab=[q for q in small if q['method']==r['method']and q['task']==r['task']]
        r['weighted']=sum(z['cost']*z['count']for z in tab)/28
        print(r['method'],r['task'],round(r['cost'],5),round(r['weighted'],5),round(r['mismatch'],5))
    save('results/hold_summary.csv',stats)
    verdict=[]
    for task in ['first3','last3']:
        def vector(m,k='cost'):
            return np.array([z[k]for z in small if z['method']==m and z['task']==task])
        for comp in ['rank_shuf','future','recon','blank','stats','energy','mismatch']:
            x=vector('rank');y=vector(comp)if comp!='mismatch'else vector('rank','mismatch')
            wins=int(sum(x<y));ok=(wins>=2 and x.mean()<y.mean())
            verdict.append(dict(task=task,control=comp,gain=(y-x).mean(),wins=wins,passed=int(ok)))
    save('results/hold_checks.csv',verdict)
    print('gates',sum(v['passed']for v in verdict),len(verdict))
if __name__=='__main__':main()
