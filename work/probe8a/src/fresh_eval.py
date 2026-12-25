"""Matched object trials with no validation labels. Also verify original 64-demo scores."""
from evaluate import N,features,standard,tasks,seeds,write
from pathlib import Path
import numpy as np,csv,hashlib,re
def check_files():
    checked=set()
    for report in ('logs/82469.out','results/frozen.sha256','results/extra.sha256'):
        for line in Path(report).read_text().splitlines():
            if not re.match('^[0-9a-f]{64}  ',line):continue
            digest,name=line.split()
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
            checked.add(name)
    assert len(checked)==39,len(checked)
    print('sha256 OK',len(checked))

def ridge(x,y,alpha=.01):
    a=standard(x.astype(float))
    c=a[:64].mean(0)
    v=a[:64]-c
    z=y[:64]-y[:64].mean(0)
    w=np.column_stack([np.linalg.solve(v@v.T+64*t*np.eye(64),y0) for t,y0 in zip(np.broadcast_to(alpha,3),z.T)])
    return ((a[N:]-c)@v.T)@w+y[:64].mean(0)
def run():
    check_files()
    h=np.load('data/held.npz');hh=np.load('data/new_held.npz')
    ids=np.concatenate([h['meta'][:,1:],hh['meta']])
    assert len(ids)==len(np.unique(ids,axis=0))==5120
    w=h['w'];y=standard(w);nw=hh['w']
    a=np.load('data/experience.npz')['x']
    b=np.load('data/new_x.npy')
    assert b.shape==(768,2,160,6)
    old=np.load('results/codes.npz');new=np.load('results/fresh.npz')
    baseline=features(np.concatenate([a,b.reshape(-1,160,6)]))
    # independent replay of the comparison in the primary table, including its chosen penalties
    pairs=list(csv.DictReader(open('results/pairs.csv')))
    errors=[]
    for row in csv.DictReader(open('results/per_seed.csv')):
        k=row['method'];key=k+'_'+row['seed']
        if row['n']!='64' or (key not in old and k not in baseline):continue
        x=old[key] if key in old else baseline[k][:len(w)]
        l,r=np.array([(int(p['left']),int(p['right']))for p in pairs if p['split']==row['split']]).T
        pred=ridge(x,y,[float(row[t+'Alpha'])for t in tasks])
        errors.append(abs(((y[l]-y[r])*np.sign(pred[l-N]-pred[r-N])).mean()/np.abs(y[l]-y[r]).mean()-float(row['skill'])))
    print('primary scores replay',len(errors),'max diff',max(errors))
    assert max(errors)<1e-6
    sets={k:[(0,np.concatenate([v[:N],v[len(w):]]))]for k,v in baseline.items()}
    for key in new.files:
        if key.endswith('_old'):continue
        name,seed=key.rsplit('_',1)
        tr=old[key] if key in old else new[key+'_old']
        sets.setdefault(name,[]).append((int(seed),np.concatenate([tr[:N],new[key].reshape(-1,8)])))
    l,r=np.random.default_rng(840055).permutation(len(nw)).reshape(-1,2).T
    write('fresh_pairs',[dict(pair=i,left=a,right=b)for i,(a,b)in enumerate(zip(l,r))])
    truth=(nw[l]-nw[r])/w[:N].std(0)
    blind=.5*abs(truth);splits=['familiar','changed']
    def score(loss):
        return dict(skill=1-loss.mean()/blind.mean(),**dict(zip(tasks,1-loss.mean(0)/blind.mean(0))))
    details=[];summary=[];store={}
    for name,variants in sets.items():
        buf=[]
        for seed,x in variants:
            pred=ridge(x,y).reshape(768,2,3)
            loss=blind[:,None,:]*(1-np.sign(truth[:,None,:])*np.sign(pred[l]-pred[r]))
            buf.append(loss)
            for j,s in enumerate(splits):
                details.append(dict(method=name,split=s,seed=seed,**score(loss[:,j])))
        for j,s in enumerate(splits):
            z=np.mean(buf,axis=0)[:,j]
            store[name,s]=z
            scores=[score(v[:,j])['skill']for v in buf]
            row=dict(method=name,split=s,**score(z),seedMin=min(scores),seedMax=max(scores))
            print(name,s,*(round(row[k],4)for k in ['skill']+tasks))
            summary.append(row)
    write('fresh_per_seed',details);write('fresh_summary',summary)
    np.savez('results/fresh_losses.npz',**{k+'__'+j:v for (k,j),v in store.items()})
    mat=np.random.default_rng(840056).multinomial(384,np.ones(384)/384,10000)/384
    out=[]
    def compare(a,b):
        d=store[b]-store[a]
        for j,t in enumerate(tasks+['skill']):
            u,v=(d[:,j],blind[:,j]) if j<3 else (d.mean(1),blind.mean(1))
            lo,hi=np.quantile((mat@u)/(mat@v),[.025,.975])
            out.append(dict(base=a[0],split=a[1],other=b[0],condition=b[1],task=t,delta=u.mean()/v.mean(),low=lo,high=hi))
    for s in splits:
        for k in sets:
            if k!='future':compare(('future',s),(k,s))
        compare(('horizontal',s),('vertical',s))
    for k in sets:compare((k,'changed'),(k,'familiar'))
    write('fresh_paired',out)
if __name__=='__main__':run()
