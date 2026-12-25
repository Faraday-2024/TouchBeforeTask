"""Independent tapes for the post-hoc pulse result. Does not change the primary analysis."""
from fork import *
import io,csv,sys

def write(name,records):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=records[0].keys())
    w.writeheader()
    w.writerows(records)
    file=Path('diagnostics')/(name+'.csv')
    file.parent.mkdir(exist_ok=True)
    data=b.getvalue().encode('utf8')
    if '--verify' in sys.argv:
        assert file.read_bytes()==data
        print(stamp(),'Matched',file,flush=True)
    else:
        with file.open('xb') as f:f.write(data)

def report(rows):
    bycase={k:[r for r in rows if r['case']==k] for tag in ['same','phase'] for k in both(tag)}
    boot=resamples(SAMPLE,840277)
    weights=np.vstack([np.ones(SAMPLE),boot*SAMPLE])
    data=[]
    for tag in ['same','phase']:
        num={}
        den={}
        arms={}
        mix={}
        for k in both(tag):
            d=bycase[k]
            assert [r['rep'] for r in d]==list(range(SAMPLE))
            def col(f):return np.array([r[f] for r in d],float)
            ok=col('eligible')
            actual=col('big')
            a,b=col('early4_cost'),col('late64_cost')
            den[k]=weights@ok
            p=np.divide(weights@(ok*actual),den[k],out=np.zeros(len(weights)),where=den[k]>0)
            # Sum the counterfactual loss gap on the paired paths for each assigned frequency.
            num[k]=p*(weights@(ok*(a-b)))-weights@(ok*actual*(a-b))
            arms[k]=np.array([ok@col(f) for f in ['big','early4_paid','late64_paid','early4_cost','late64_cost','none_cost']])
            mix[k]=ok@np.where(actual,a,b)
            ix=np.where(ok>0)[0]
            check=np.mean([np.sum((actual[ix]-np.roll(actual[ix],l))*(b[ix]-a[ix])) for l in range(len(ix))])
            assert abs(check-num[k][0])<1e-10
        for label,cs in [(tag,both(tag))]+[(k,[k]) for k in both(tag)]:
            n=sum(den[k] for k in cs)
            assert (n>0).all()
            v=sum(num[k] for k in cs)/n
            count=sum(arms[k] for k in cs)
            calc=sum(mix[k] for k in cs)/n[0]
            lo,hi=np.quantile(v[1:],[.025,.975])
            data.append(dict(group=label,total=len(cs)*SAMPLE,eligible=int(n[0]),large=int(count[0]),
               early_paid=int(count[1]),late_paid=int(count[2]),early=count[3]/n[0],late=count[4]/n[0],
               neither=count[5]/n[0],based=calc,shuffle=calc+v[0],gain=v[0],lo=lo,hi=hi))
    return data

def measure():
    lib,_,te,scale=load()
    tab=Tables(lib)
    w=World(te,lib.m,scale,SAMPLE,839713)
    phase=np.random.default_rng(839931).integers(0,64,w.n)
    rows=[]
    for tag in ['same','phase']:
        for k,name in enumerate(both(tag)):
            if tag=='same':
                stress_scene(w,lib.m,'pulse_'+name[-1])
            else:
                start,_,on,_,_=stress_scene(w,lib.m,'long_'+name[-1])
                short=on&(((np.arange(T)[:,None]-start-phase)%64)<4)
                assert (short.sum(0)==96).all()
                w.read[...,k][short]=w.obs[...,k+1][short]
            h=run(tab,w.obs[...,0],w.read,w.feedback,ARMS,Fork)
            add=score(w,name,h)
            for r in add:r['phase']=32 if tag=='same' else int(phase[r['rep']])
            rows.extend(add)
            del h
            print(stamp(),name,'paired prefix verified',flush=True)
    summary=report(rows)
    write('pulse_series',rows)
    write('pulse_summary',summary)
if __name__=='__main__':execute('pulsecheck',measure)

