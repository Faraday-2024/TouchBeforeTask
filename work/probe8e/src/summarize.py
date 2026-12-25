"""Block-paired decisions from sealed criteria, averaging seed losses before contrasts."""
from shared import *
from collections import defaultdict
def reduce(rows,keys,measure):
    b=defaultdict(list)
    for row in rows:b[tuple(row[k]for k in keys)].append(row)
    out=[]
    for k,v in b.items():
        out.append(dict(**dict(zip(keys,k)),**{m:np.mean([float(r[m])for r in v]) for m in measure}))
    return out
def main():
    detail=read('results/detail.csv')
    orig=read('results/direct.csv')
    ids=['case','content','action','method']
    f=reduce(detail,ids+['task','rule'],['norm','mae','mse','weight'])
    d=reduce(orig,ids,['ratio','mse','mae'])
    write('results/blocks.csv',f);write('results/original.csv',d)
    stat=reduce(f,['case','method','task','rule'],['norm','mae','mse','weight'])
    osh=reduce(d,['case','method'],['ratio','mse','mae'])
    write('results/aggregate.csv',stat)
    write('results/head_summary.csv',osh)
    look={(r['task'],r['method'],r['rule'],r['content'],r['action']):r['norm']for r in f if r['case']=='new'}
    look.update({('direct',r['method'],'native',r['content'],r['action']):r['ratio'] for r in d if r['case']=='new'})
    names=sorted(set(r['content']for r in f))
    def values(task,method,rule):
        return np.array([[look[(task,method,rule,s,k)]for s in names]for k in ['0','1']])
    gates=[];deltas=[]
    def compare(task,rule,m,ctrl,crule,kind):
        x=values(task,m,rule)
        y=values(task,ctrl,crule)
        diff=y-x
        wins=int((diff>0).sum())
        ok=(wins>=8 and diff.mean(1).min()>0)
        hdr=dict(kind=kind,task=task,model=m,rule=rule,control=ctrl,other_rule=crule)
        gates.append(dict(**hdr,model_avg=x.mean(),control_avg=y.mean(),gain=diff.mean(),to_vertical=diff[0].mean(),to_rotation=diff[1].mean(),
                          wins=wins,passed=int(ok)))
        for j,c in enumerate(names):
            deltas.append(dict(**hdr,content=c,to_vertical=diff[0,j],to_rotation=diff[1,j],mean=diff[:,j].mean()))
    for ctrl in ['carry','absolute','res_shuf']:compare('direct','native','residual',ctrl,'native','original')
    for task in ['variation','spread','effort']:
        for ctrl in ['absolute','res_shuf','recon','stats','carry','blank']:
            if ctrl=='carry' and task=='effort':continue
            compare(task,'trust4','residual',ctrl,'trust4','transfer')
        compare(task,'trust4','residual','residual','bias4','trust')
        compare(task,'trust4','residual','blank','trust4','trust')
    write('results/gates.csv',gates);write('results/deltas.csv',deltas)
    seed=reduce([r for r in detail if r['case']=='new'],['method','seed','task','rule'],['norm','mae'])
    write('results/seeds.csv',seed)
    print('cases',len(f),len(d),len(gates),len(deltas))
    for row in osh:
        if row['case']=='new':print('head',row['method'],round(row['ratio'],4))
    for row in stat:
        if row['case']=='new'and row['rule']=='trust4'and row['task']!='level':print(row['task'],row['method'],round(row['norm'],4),round(row['weight'],4))
    for kind in ['original','transfer','trust']:
        h=[r for r in gates if r['kind']==kind]
        print(kind,sum(r['passed']for r in h),'/',len(h))
if __name__=='__main__':main()
