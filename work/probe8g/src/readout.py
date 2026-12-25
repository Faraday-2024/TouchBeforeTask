"""Post-freeze decision stage. Surface names/mass/settings appear only in the join and offline error analysis."""
from core import *
import time
BASE=['rank','rank_shuf','future','recon','latent','delta','shuffle','random']
NEW=['cross','cross_break','choice','choice_break','choice_shuffle']
SIMPLE=['stats','energy','blank','pca','bins']
RUNS=[(name,s)for name in BASE+NEW for s in SEEDS]+[(name,0)for name in SIMPLE]
def stats(y,p):
    # Same surface and first probe. Rows ordered by mass, then setting.
    assert y.shape==p.shape==(24,2)
    e=penalty(y,p);alt=penalty(y[:,None],p[None,:])
    i=np.arange(24);same=i[:,None]==i
    fixed_mass=i[:,None]//4==i//4;fixed_dyn=i[:,None]%4==i%4
    expect=lambda mask:alt[mask].mean(0)
    assert (fixed_mass&~same).sum()==24*3 and (fixed_dyn&~same).sum()==24*5
    assert (~fixed_mass&~fixed_dyn).sum()==24*15
    # All pairs include self in the projection identity, excluded from interventions.
    all_=alt.mean((0,1));mass=expect(fixed_mass);dyn=expect(fixed_dyn)
    cost=e.mean(0)
    return dict(cost=cost,mismatch=expect(~same),vary_setting=expect(fixed_mass&~same),
        vary_mass=expect(fixed_dyn&~same),vary_both=expect(~fixed_dyn&~fixed_mass),
        independent=all_,mass_component=all_-mass,setting_component=all_-dyn,
        interaction=mass+dyn-cost-all_,mean_gap=abs(y).mean(0),
        predicted_positive=(p>0).mean(0),wrong=(y*p<0).mean(0)+.5*(p==0).mean(0))
def main():
    base=load('data/codes.npz');base.update(load('data/ctrl_codes.npz'));net=load('results/frozen.npz')
    assert len(net)==570
    previous={(int(r['fold']),int(r['first']),r['method'],int(r['seed']),r['task']):float(r['cost'])for r in read('data/comparison.csv')}
    w,_=data();peak=peaks(w)
    rows=[];index=[];pp=[];report=[];maxd=0
    for g,tr,te,r,q in paired():
        f=g['fold'];ids=np.r_[tr.ravel(),te.ravel()]
        assert np.array_equal(ids,net[f'idx_{f}'])and np.array_equal(ids,base[f'idx_{f}'])
        x=w[ids,:64]
        controls=simple(x,x[:192].mean((0,1)),x[:192].std((0,1)).clip(1e-8))
        delta=gap(peak,r);unit=abs(delta).mean(0);assert min(unit)>0
        y=gap(peak,q)/unit
        for name,seed in RUNS:
            key=f'{f}.{name}.{seed}'
            z=(controls[name] if seed==0 else (net if name in NEW+['rank'] else base)[key]).astype('d')
            assert z.shape==(240,8)and np.isfinite(z).all()
            if name=='rank':
                d=np.max(abs(z-base[key]));maxd=max(d,maxd)
                report.append(dict(fold=f,seed=seed,maxdiff=d))
                equal(z,base[key])
            for first in [0,1]:
                a=z[first::2];p=lin(a[:96],delta,1)(a[96:])/unit
                info=dict(**g,method=name,seed=seed,first=first)
                index.append(info);pp.append(np.stack([p,y],axis=-1))
                measures=stats(y,p)
                for j,task in enumerate(TASKS):
                    row=dict(**info,task=task,**{k:v[j]for k,v in measures.items()})
                    rows.append(row)
                    mark=(f,first,name,seed,task)
                    if mark in previous:equal(row['cost'],previous.pop(mark))
    assert len(rows)==5280 and len(index)==2640 and not previous
    print('Matched 08F original comparison; rank max delta',maxd)
    save('results/writer_anchor.csv',report)
    save('results/writer_index.csv',index)
    np.savez_compressed('results/writer_predictions.npz',data=np.stack(pp))
    save('results/writer_detail.csv',rows)
    keys=list(measures)
    by=aggregate(rows,['surface','method','task'],keys)
    summary=aggregate(by,['method','task'],keys)
    save('results/writer_summary.csv',summary)
    save('results/writer_surfaces.csv',by)
    save('results/writer_seeds.csv',aggregate(rows,['seed','method','task'],keys))
    save('results/writer_motions.csv',aggregate(rows,['option0','option1','method','task'],keys))
    checks=[]
    for task in TASKS:
        surf=sorted(set(r['surface'] for r in by))
        cost={(r['method'],r['surface']):r['cost']for r in by if r['task']==task}
        for method in ['cross','choice']:
            for control in [method+'_break']+(['choice_shuffle']if method=='choice'else[])+['rank','future','recon','latent','stats','energy','blank']:
                diff=np.array([cost[control,s]-cost[method,s]for s in surf])
                wins=int((diff>1e-12).sum())
                checks.append(dict(task=task,method=method,control=control,gain=diff.mean(),wins=wins,
                    worst=diff.min(),best=diff.max(),passed=int(diff.mean()>0 and wins>=4)))
    save('results/writer_checks.csv',checks)
    for r in summary:
        print(r['task'],r['method'],*[round(r[k],5)for k in ['cost','mismatch','vary_mass','vary_setting']])
if __name__=='__main__':main()
