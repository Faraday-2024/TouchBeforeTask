from common import *
W=weights(384,1647101)
fields='checks train deployed total curve_mse integral wrong miss old mid high'.split()
keys=['horizon','world','policy']
v=pack(read('price'),keys,fields,384)
for (h,w,m),x in list(v.items()):
    n=int(h)
    np.testing.assert_allclose((x[:,1]*48+n*x[:,2])/(48+n),x[:,3],atol=1e-13)
    if m in ('cycle','variance','immediate','random'):assert np.all(x[:,0]==48)
    diff=x[:,5]-.16*x[:,4]
    base=v[h,w,'across']
    np.testing.assert_allclose(diff,base[:,5]-.16*base[:,4],rtol=0,atol=1e-13)
    if m not in ('across','fixedprice','cap_cycle','cap_var'):assert np.array_equal(x[:,:2],v['8',w,m][:,:2])
for h in ('8','96'):
    for m in sorted({k[2]for k in v}):
        v[h,'main',m]=np.mean([v[h,w,m]for w in ('early','late','center','split')],0)
s=table(v,fields,keys)
write('price_mean',s)
out=[];deltas=[]
for h,w,m in v:
    if m not in ('variance','across') or w not in ('new','main'):continue
    for b in sorted({k[2]for k in v}):
        if m==b:continue
        for j,col in enumerate(fields):
            x=v[h,w,m][:,j];y=v[h,w,b][:,j]
            out.append(dict(horizon=h,world=w,method=m,other=b,metric=col,value=x.mean(),base=y.mean()))
            deltas.append(y-x)
for idx in range(0,len(out),40):
    q=W@np.stack(deltas[idx:idx+40]).T
    lo,hi=np.quantile(q,[.025,.975],axis=0)
    for j,row in enumerate(out[idx:idx+40]):
        row.update(gain=deltas[idx+j].mean(),low=lo[j],high=hi[j])
write('price_paired',out)
for h in ['8','96']:
    for w in ['main','new']:
        print(h,w,' COUNT / TRAIN / DEPLOY / TOTAL / ERROR / INTEGRATED / ORIGINAL')
        for r in s:
            if r['horizon']==h and r['world']==w:print(r['policy'],*[round(r[f],6)for f in fields[:6]+['old']])
        for r in out:
            if r['horizon']==h and r['world']==w and ((r['method']=='across' and r['other']in ('cap_var','cap_cycle','fixedprice') and r['metric']=='total') or (r['method']=='variance' and r['other'] in ('random','cycle','immediate') and r['metric']=='deployed')):print(r['method'],r['other'],r['metric'],*[round(r[f],6)for f in ['gain','low','high']])
