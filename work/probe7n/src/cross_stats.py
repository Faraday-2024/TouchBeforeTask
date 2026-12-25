from common import *
W=weights(256,1629101)
keys=['source','deploy','world'];fields='train loss combined checks wrong miss skip stop caught frozen no_early'.split()
v=pack(read('cross'),keys,fields,256)
for a in ['learn','band']:
    for b in ['learn','band']:
        v[a,b,'main']=np.mean([v[a,b,w] for w in ['early','late','center','split']],0)
summary=table(v,fields,keys)
write('cross_mean',summary)
res=[]
for a,b in [('learn','learn'),('band','band'),('band','learn'),('learn','band')]:
    for x,y in [(a,'band' if b=='learn' else 'learn'),('band' if a=='learn' else 'learn',b),('band','band')]:
        if (a,b)==(x,y):continue
        key=f'{a} {b} vs {x} {y}'
        for metric in ['loss','combined']:
            if any(r['key']==key and r['metric']==metric for r in res):continue
            j=fields.index(metric)
            res.append(dict(key=key,metric=metric,**stats(v[x,y,'main'][:,j]-v[a,b,'main'][:,j],W)))
write('cross_paired',res)
for r in summary:
    if r['world']=='main' or (r['source']==r['deploy']=='learn'):print(*[x if isinstance(x,str)else round(x,5) for x in r.values()])
for r in res:
    if r['metric']=='loss':print(r['key'],*[round(r[s],6)for s in ('gain','low','high')])
keys=['source','twin'];fields='equal_path equal_spoof early_mse early_cost train spoof'.split()
u=pack(read('twins'),keys,fields,256)
z=table(u,fields,keys);write('twin_mean',z)
for r in z:print(*[x if isinstance(x,str)else round(x,5) for x in r.values()])
a=pack(read('persistence'),['source','world','episode'],['count'],256)
data=[]
for (s,w,t),n in a.items():
    if t!='1':assert np.all((n==0)|(a[s,w,str(int(t)-1)]>0))
    data.append(dict(source=s,world=w,episode=t,mean=n.mean(),zero=(n==0).mean()))
write('persistence_mean',data)
