from common import *
W=weights(256,1659101)
fields='checks train deploy total integrated curve_mse still'.split()
keys=['horizon','world','policy']
v=pack(read('stop'),keys,fields,512)
out=[]
for h in ('8','96'):
    for pol in ('self','fixed','all','within','swap'):
        v[h,'main',pol]=np.mean([v[h,w,pol]for w in ('early','late','center','split')],0)
    assert np.array_equal(v[h,'main','self'][:,0],v[h,'main','swap'][:,0])
    for w in ('early','late','center','split','new','main','later','sooner'):
        a=v[h,w,'self']
        b=v[h,w,'within']
        assert np.array_equal(a[:,0].reshape(-1,2)[:,::-1],b[:,0].reshape(-1,2))
        for pol in ('all','fixed','within','swap'):
            if (h,w,pol)not in v:continue
            c=v[h,w,pol]
            for ix in [3,4,5]:
                d=(c[:,ix]-a[:,ix]).reshape(-1,2).mean(1)
                out.append(dict(horizon=h,world=w,other=pol,metric=fields[ix],method=a[:,ix].mean(),base=c[:,ix].mean(),**stats(d,W)))
s=table(v,fields,keys)
write('stop_mean',s);write('stop_paired',out)
for r in s:
    if r['world'] in ('main','new','later','sooner') and (r['policy']=='self' or r['world']=='main'):
        print(*[x if isinstance(x,str)else round(x,6) for x in r.values()])
for x in out:
    if x['world'] in ('main','new','later','sooner') and x['metric']=='total':
        print(x['horizon'],x['world'],x['other'],*[round(x[k],6)for k in ('gain','low','high')])
