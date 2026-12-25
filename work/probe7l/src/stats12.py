"""Cluster bootstrap, each independent index has all conditions in its cluster."""
from actions12 import *
from fixed12 import FIX
from evaluate import rows
from collections import defaultdict
def cell(data,n):
    holder=defaultdict(list)
    for r in data:holder[r['case'],r['policy']].append(r)
    fields=list(data[0])[3:]
    out={}
    for key,rec in holder.items():
        assert [int(x['rep']) for x in rec]==list(range(n))
        out[key]=np.asarray([[float(x[k]) for k in fields] for x in rec])
        assert np.isfinite(out[key]).all()
    return out,fields
def aggregate(data,arms,n,groups,seed,comp,metrics,study):
    v,names=cell(data,n)
    w=weights(n,seed)
    sums=[];diffs=[]
    for g,cases in groups.items():
        idx=np.arange(n)
        if g in ('slide','press'):
            idx=idx[idx%2==int(g=='press')]
            w0=weights(len(idx),seed+int(g=='press')+1)
        else:w0=w
        a={p:np.mean([v[c,p][idx] for c in cases],axis=0) for p in arms}
        for p,x in a.items():
            d=dict(zip(names,x.mean(0)))
            if d.get('right',1)<0:d['right']=''
            sums.append(dict(study=study,group=g,policy=p,n=len(idx)*len(cases),**d))
        for p,base in comp:
            for f in metrics:
                j=names.index(f)
                if f=='right' and (a[p][:,j]<0).any():continue
                sign=1 if f in ['right','correct','sensitivity','detected'] else -1
                delta=sign*(a[p][:,j]-a[base][:,j])
                diffs.append(dict(study=study,group=g,policy=p,ref=base,metric=f,**ci(delta,w0)))
    return sums,diffs
GROUP={'main':MAIN,'same':['ff','ss'],'swap':['fs','sf'],'slide':MAIN,'press':MAIN,**{c:[c] for c in MAIN}}
OG={**GROUP,'static':['stable','perm'],'noflip':MAIN+['stable','perm','coin','multi'],
    'drift':SUB[:4],**{c:[c] for c in EXTRA+SUB}}
def do_fixed(verify):
    cp=[('ref','task'),('ref','none'),('ref','other'),('other','task'),('task','none')]
    a,b=aggregate(rows('fixed'),FIX,96,GROUP,1229101,cp,['future','now','right','brier','correct'],'fixed')
    t,u=aggregate(rows('twins'),FIX,96,{'main':['f','s'],'fast':['f'],'slow':['s']},
        1229101,cp,['same32','same128','same512','same_end'],'twins')
    for k,x in zip(['fixed_summary','fixed_paired','twin_summary','twin_paired'],[a,b,t,u]):table(k,x,verify)
def do_actions(verify):
    arms=ACTIVE+['yoked']
    cp=[('auto',x) for x in arms[1:]]+[('ref',x) for x in ['pair','first','organic','random','top','none']]+[('top','local')]
    a,b=aggregate(rows('actions'),arms,128,OG,1249101,cp,
            ['loss','premium','regret','fee','review','future','now','right','report','mis'],'actions')
    table('action_summary',a,verify)
    table('action_paired',b,verify)
if __name__=='__main__':
    fn=do_fixed if '--fixed' in sys.argv else do_actions
    run_once('stats_'+fn.__name__,lambda:fn('--verify' in sys.argv))

