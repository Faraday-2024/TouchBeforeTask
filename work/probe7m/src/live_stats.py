"""Four panels plus calibrated checks. We cluster all variants with one sequence number."""
from live13 import *
from collections import defaultdict
def summarize(check):
    g=defaultdict(list)
    for r in rows('live'):
        fs=list(r)[6:]
        g[float(r['rate']),float(r['d']),r['case'],r['policy']].append([float(r[f]) for f in fs])
    v={k:np.array(q) for k,q in g.items()}
    assert all(x.shape==(N,len(fs)) for x in v.values())
    weights0=weights(N,1519101)
    sums=[];cp=[]
    for f in (0.,1.,.25):
        for tag,ds,cs in [('main',[.16,.32],['same','shift']),('weak',[.16],['same','shift']),('strong',[.32],['same','shift'])]+[(name,[.16,.32],[name]) for name in TYPES]:
            z={}
            for p in RULES:
                arr=np.mean([v[f,d,c,p] for d in ds for c in cs],0)
                z[p]=arr
                rec=dict(zip(fs,arr.mean(0)))
                if tag not in ['shift','return']:
                    for name in ['delay','censored','read128','open128','loss128']:rec[name]=''
                if tag=='fast':rec['pre_alert']=''
                sums.append(dict(group=tag,rate=f,policy=p,**rec))
            for p in RULES[1:]:
                for k in (['loss','regret','probe','brier'] if tag!='shift' else ['loss','probe','delay','open128','read128','loss128']):
                    j=fs.index(k)
                    sign=1 if k in ['read128','open128'] else -1
                    cp.append(dict(group=tag,rate=f,policy='plan',ref=p,metric=k,
                        **info(sign*(z['plan'][:,j]-z[p][:,j]),weights0)))
    table('live_summary',sums,check);table('live_paired',cp,check)
if __name__=='__main__':once('live_stats',summarize)

