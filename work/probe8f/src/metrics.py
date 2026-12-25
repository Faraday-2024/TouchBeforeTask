"""Descriptive summaries of the native and decision tasks; no fitting or hyperparameter choices."""
from shared import *
def ratio(a,b):return a/b if b>0 else float('nan')
def main():
    m=read('results/main.csv');table=[]
    for key in ['source','target','surface']:
        for (sensor,case,name)in sorted(set((r['sensor'],r['case'],r[key])for r in m)):
            v=[r for r in m if r['sensor']==sensor and r['case']==case and r[key]==name]
            mean=lambda k:np.mean([float(r[k])for r in v])
            out=dict(sensor=sensor,case=case,group=key,name=name,count=len(v),ridge=mean('ridge_r'),check=mean('check_r'),
                     weight=mean('weight'),shuffle=mean('shuffle_r'),pooled_ridge=ratio(mean('ridge'),mean('carry')),
                     pooled_check=ratio(mean('check'),mean('carry')),pooled_shuffle=ratio(mean('shuffle'),mean('carry')),
                     improve=sum(float(r['ridge'])>float(r['check'])for r in v),beat=sum(float(r['check'])<float(r['carry'])for r in v))
            table.append(out)
    save('results/strata.csv',table)
    raw=read('results/choices.csv')
    zero=[r for r in raw if float(r['price'])==.05]
    metrics=[]
    for task,method in sorted(set((r['task'],r['method'])for r in zero)):
        v=[r for r in zero if r['method']==method and r['task']==task]
        means=lambda k:np.mean([float(s[k])for s in v])
        seed=sorted(set(r['seed']for r in v))
        vals=[np.mean([float(s['cost'])for s in v if s['seed']==sd])for sd in seed]
        z=dict(task=task,method=method,cost=means('cost'),rate=means('rate'),low=ratio(means('low_take'),means('low_count')),
                high=ratio(means('high_take'),means('high_count')),minseed=min(vals),maxseed=max(vals),
                paid=means('cost')-means('regret'),stop=means('stop'),always=means('always'),random=means('uniform'),swap=means('mismatch'),oracle=means('oracle'))
        metrics.append(z)
    save('results/rates.csv',metrics)
    gates=read('results/choice_gates.csv')
    for task in ['first3','last3']:
        h={r['control']:r['passed']=='1'for r in gates if r['task']==task}
        useful=all(h[k]for k in ['stop','always','uniform','mismatch'])
        reuse=useful and all(h[k]for k in ['shuffle','recon','pca','stats','bins','blank'])
        print(task,'active',useful,'transfer',reuse,'vs wide',h['wide'])
    with np.load('results/decision.npz')as z:arr=z['values']
    scenarios=read('results/scenario.csv')
    assert arr.shape==(1560,2,24,7)
    for j,t in enumerate(['first3','last3']):
        subset=[i for i,r in enumerate(scenarios)if r['method']=='future'and r['seed']=='11']
        for i in subset:
            q=scenarios[i]
            twin=next(k for k in subset if scenarios[k]['fold']==q['fold'] and scenarios[k]['first']!=q['first'])
            np.testing.assert_allclose(arr[i,j,:,0],arr[twin,j,:,0])
            np.testing.assert_allclose(arr[i,j,:,2],arr[twin,j,:,2],rtol=2e-6,atol=1e-6)
        print(t,'same fully observed choice predicted in both probe orders',len(subset))
if __name__=='__main__':main()
