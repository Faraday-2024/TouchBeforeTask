from common import *
def contrast(name,bags,fields,groups,plans,pairs,seed,metrics):
    data=[];rows=[];indices=list(metrics)
    for g in groups:
        for a,b in pairs:
            u,v=bags[g,a],bags[g,b]
            for m in indices:
                j=fields.index(m)
                data.append(v[:,j]-u[:,j])
                rows.append(dict(world=g,method=a,other=b,metric=m,value=u[:,j].mean(),base=v[:,j].mean()))
    N=len(data[0]);W=weights(N,seed)
    for start in range(0,len(rows),48):
        delta=W@np.stack(data[start:start+48]).T
        ll,hh=np.quantile(delta,[.025,.975],axis=0)
        for k,x in enumerate(rows[start:start+48]):
            x.update(gain=data[start+k].mean(),low=ll[k],high=hh[k])
    write(name+'_paired',rows)
    write(name+'_mean',table(bags,fields,['world','policy']))
    return rows
def addgroups(bags,plans,g):
    for p in plans:
        for key,parts in g.items():
            bags[key,p]=np.mean([bags[w,p] for w in parts],0)
def view(out,worlds,metrics):
    for r in out:
        if r['world']in worlds and r['metric']in metrics:
            print(*[r[k]for k in ('world','method','other','metric')],*[round(r[k],6)for k in ('gain','low','high')])
def summarize(v,worlds,pols,fields,metrics):
    for w in worlds:
        print(w,' '.join(metrics))
        for p in pols:print(p,' '.join('%.6f'%z for z in v[w,p].mean(0)[[fields.index(m)for m in metrics]]))

