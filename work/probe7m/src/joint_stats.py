"""Budget and deployment contrasts on the combination experiments."""
from joint13 import *
from collections import defaultdict
PANEL={'main':NAMES[:4],'hold':NAMES[:2],'cancel':NAMES[2:4],**{c:[c] for c in NAMES}}
def analyze(verify):
    data=rows('joint')
    fields=list(data[0])[4:]
    w=weights(N,1479301)
    d=defaultdict(list)
    for r in data:
        assert int(r['spent'])==sum(int(r[k])*j for j,k in enumerate(['one','two','three','four'],1))
        assert int(r['spent'])==(0 if r['policy']=='old' else int(r['stage']))
        assert abs(float(r['loss'])-float(r['regret'])-int(r['spent'])*.04/1024)<1.e-11
        d[r['case'],r['policy'],int(r['stage'])].append([float(r[k]) for k in fields])
    z={k:np.array(v) for k,v in d.items()}
    assert all(q.shape==(N,len(fields)) for q in z.values())
    out=[];cp=[]
    for g,cases in PANEL.items():
        for t in STAGES:
            obs={}
            for name in RULE:
                x=np.mean([z[c,name,t] for c in cases],0)
                obs[name]=x
                r=dict(zip(fields,x.mean(0)))
                if g=='null':r.update(exact='',certain='')
                out.append(dict(group=g,policy=name,stage=t,**r))
            if g not in ('main','hold','cancel') and t!=192:continue
            for a in ['info','impact']:
                for name in RULE:
                    if name==a:continue
                    for k in ['loss','short','exact','correct','repair']:
                        j=fields.index(k)
                        sign=1 if k in ('exact','correct') else -1
                        if g=='null' and k=='exact':continue
                        v=sign*(obs[a][:,j]-obs[name][:,j])
                        cp.append(dict(group=g,policy=a,stage=t,ref=name,metric=k,**info(v,w)))
    table('joint_summary',out,verify)
    table('joint_paired',cp,verify)
if __name__=='__main__':once('joint_stats',analyze)

