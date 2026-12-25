"""Economic tests. Reconstruct all adaptive decisions from the ledger of checkpoints."""
from economy import *
from collections import defaultdict
def results(verify):
    data=rows('deployment')
    labels=defaultdict(list)
    n=128
    for row in data:
        labels[int(row['h']),row['case'],row['policy'],row['stop']].append(row)
    names=['loss','spent','regret','mse','act']
    store={}
    for key,q in labels.items():
        assert [int(z['rep']) for z in q]==list(range(n))
        store[key]=np.array([[float(z[k]) for k in names] for z in q])
        x=store[key]
        np.testing.assert_allclose(x[:,0],x[:,2]+x[:,1]*PRICE/key[0],atol=1e-12,rtol=0)
        if key[-1].isdigit():assert (x[:,1]==int(key[-1])).all()
    tags=[str(k) for k in BUDGET]+['confidence','learn','chosen']
    rng=weights(n,1459101)
    ledger=[];paired=[]
    for h in HORIZONS:
        for c in TEST:
            for a in AGENTS:
                checkpoints=np.stack([store[h,c,a,t] for t in tags[:9]])
                for tag in tags[9:]:
                    v=store[h,c,a,tag]
                    which=np.rint(v[:,1]/32).astype(int)
                    np.testing.assert_array_equal(v,checkpoints[which,np.arange(n)])
        for g,cases in {'main':MAIN,'small':MAIN[::2],'big':MAIN[1::2],**{k:[k] for k in TEST}}.items():
            vals={};sel=store[h,cases[0],'side','learn']
            for a in AGENTS:
                for b in tags:
                    z=np.mean([store[h,c,a,b] for c in cases],axis=0)
                    vals[a,b]=z
                    ledger.append(dict(group=g,h=h,policy=a,stop=b,**dict(zip(names,z.mean(0)))))
            us=vals['side','learn']
            for (p,tag),v in vals.items():
                if g!='main' and (p not in ['side','active','focus'] or tag not in ('0','128','256','chosen','confidence','learn')):continue
                paired.append(dict(group=g,h=h,policy='side',ref=p,stop=tag,metric='loss',**info(v[:,0]-us[:,0],rng)))
    log('Every predicted stopping time reproduced from the checkpoint ledger.')
    table('economics',ledger,verify)
    table('economics_paired',paired,verify)
if __name__=='__main__':once('econometrics',results)

