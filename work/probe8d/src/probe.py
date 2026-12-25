"""Post hoc: probe same-modality consequences in already frozen codes. No representation updates."""
from common import *
def predict(z,sel,x,y):
    X=z[sel];t=y[sel];mu=t.mean(axis=0)
    return mu+(x@X.T)@np.linalg.solve(X@X.T+np.eye(len(sel)),t-mu)
def main():
    r,y,a,c=meta();time=np.array([float(s['start'])for s in r])
    e=outcome()
    x=loadx()
    results=[];clip=[]
    with np.load('results/memory.npz',allow_pickle=False)as mem:
        for f,s,t,tr,te in split(y,a,c):
            keep=mem['keep_'+str(f)]
            day='same' if len(set(r[j]['date']for j in te if a[j]==1))==1 else 'split'
            g=x[:,16:,keep].sum(2,dtype='d')
            before=np.stack([g[:,:64].mean(1),g[:,:64].std(1)],1)
            after=np.stack([g[:,64:].mean(1),g[:,64:].std(1)],1)
            for k in [0,1]:
                sel=tr[a[tr]==k];q=te[a[te]==k]
                idx=np.lexsort((time[q],y[q]));q=q[idx]
                assert np.all(y[q][::2]==y[q][1::2])
                z=standardize(mem[f'full_{f}_0'],tr,a)
                limited=np.clip(z[q],z[sel].min(0),z[sel].max(0))
                natural=predict(z,sel,z[q],e)
                robust=predict(z,sel,limited,e)
                norm=lambda p:np.mean((p-e[q])**2)/e[sel].var()
                clip.append(dict(day=day,fold=f,action=k,max_z=abs(z[q]).max(),original=norm(natural),clipped=norm(robust)))
                for method in [*trained,'pca','pre_pca','total','blank','carry']:
                    for sd in seeds if method in trained else [0]:
                        if method=='carry':p=before[q]
                        else:
                            z=standardize(mem[f'{method}_{f}_{sd}'],tr,a)
                            p=predict(z,sel,z[q],after)
                        if method=='blank':np.testing.assert_allclose(p,np.broadcast_to(after[sel].mean(0),p.shape))
                        mse=np.mean((p-after[q])**2,0)/after[sel].var(0)
                        hit=(np.sign((p[::2]-p[1::2])*(after[q][::2]-after[q][1::2])).mean(0)+1)/2
                        results.append(dict(day=day,fold=f,action=k,method=method,seed=sd,level=mse[0],variation=mse[1],order_level=hit[0],order_variation=hit[1]))
    savecsv('results/probe.csv',results)
    savecsv('results/bounds.csv',clip)
    print(len(results),'rows')
    for method in dict.fromkeys(row['method']for row in results):
        print(method,*[round(np.mean([row[key]for row in results if row['day']==day and row['method']==method]),5)for day in ['same','split']for key in ['level','variation','order_level','order_variation']])
    print('same-day full',*[round(np.mean([row[k]for row in clip if row['day']=='same']),4)for k in ['original','clipped']],max(r['max_z']for r in clip if r['day']=='same'))
if __name__=='__main__':main()
