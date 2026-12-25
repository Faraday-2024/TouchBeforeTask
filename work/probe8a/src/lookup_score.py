from evaluate import N,tasks,write
from pathlib import Path
import numpy as np,hashlib
def main():
    p=Path('results/lookup.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==Path('results/lookup.sha256').read_text().split()[0]
    chosen=np.load(p)
    w=np.load('data/held.npz')['w'][:N];nw=np.load('data/new_held.npz')['w']
    scales=w.std(0)
    blind=np.abs(nw[:,None,:]-w[None,:,:]).mean(1)/scales
    print('blind absolute gap mm',blind.mean(0)*scales)
    store={}
    detail=[];rows=[];deltas=[]
    def score(err):
        return dict(gain=1-err.mean()/blind.mean(),**dict(zip(tasks,1-err.mean(0)/blind.mean(0))),
                    **dict(zip([k+'Mm'for k in tasks],err.mean(0)*scales)))
    for k in chosen.files:
        method,seed=k.rsplit('_',1)
        for j,s in enumerate(['familiar','changed']):
            i=chosen[k][:,j]
            assert (i>=0).all() and (i<N).all()
            gap=np.abs(w[i]-nw)/scales
            store.setdefault((method,s),[]).append(gap)
            detail.append(dict(method=method,condition=s,seed=seed,**score(gap)))
    mat=np.random.default_rng(852201).multinomial(768,np.ones(768)/768,10000)/768
    den=mat@blind.mean(1)
    for (method,s),arr in store.items():
        err=np.mean(arr,0)
        lo,hi=np.quantile(1-mat@err.mean(1)/den,[.025,.975])
        row=dict(method=method,condition=s,**score(err),low=lo,high=hi)
        rows.append(row)
        if s=='changed':print(method,*(round(row[k],4)for k in ['gain']+tasks+['low','high']))
        diff=(err-np.mean(store['future',s],0)).mean(1)
        lo,hi=np.quantile(mat@diff/den,[.025,.975])
        deltas.append(dict(method='future',other=method,condition=s,delta=diff.mean()/blind.mean(),low=lo,high=hi))
    write('retrieval',rows);write('retrieval_seeds',detail);write('retrieval_paired',deltas)
if __name__=='__main__':main()
