from common import *
N=192
np.testing.assert_allclose(calib(),[.309060914933967,.5461206820373906],rtol=0,atol=1e-15)
fields='loss checks fee wrong miss release first open skip alarm alarm_after curve_mse brier blind'.split()
keys=['phase','world','policy']
v=pack(read('trial'),keys,fields,N)
w=weights(N,1620101)
comp=[]
for phase in ['0','1']:
    c=.08 if phase=='0' else .16
    for k,m in list(v.items()):
        if k[0]!=phase:continue
        np.testing.assert_allclose(m[:,0],m[:,2]+m[:,3]*(.32-c)+m[:,4]*c,atol=1e-12,rtol=0)
        np.testing.assert_allclose(m[:,2],m[:,1]*1.28/(32*12),atol=1e-12)
        if k[1]=='early' and k[2]!='known':
            ii=[fields.index(h) for h in ('checks','release','first','open','skip','blind')]
            assert np.array_equal(m[:,ii],v[(phase,'spoof',k[2])][:,ii])
    for method in sorted({k[2] for k in v}):
        v[phase,'main',method]=np.mean([v[phase,s,method] for s in ('early','late','center','split')],0)
    for k,m in list(v.items()):
        if k[0]!=phase or k[2]=='learn':continue
        for metric in ['loss','curve_mse','brier','wrong','miss','checks','alarm']:
            j=fields.index(metric)
            u=v[phase,k[1],'learn'][:,j]
            q=m[:,j]
            comp.append(dict(phase=phase,world=k[1],other=k[2],metric=metric,learn=u.mean(),base=q.mean(),**stats(q-u,w)))
s=table(v,fields,keys)
write('summary',s);write('paired',comp)
for r in s:
    if r['world']=='main' or (r['policy'] in ('learn','band') and r['world'] in ('constant','spoof','return','early','late')):
        print(r['phase'],r['world'],r['policy'],' '.join('%s=%.5f'%(k,r[k])for k in ['loss','checks','first','open','curve_mse','alarm','wrong','miss']))
for x in comp:
    if x['world']=='main' and x['metric']=='loss':
        print(x['phase'],x['other'],*[round(x[s],6) for s in ('gain','low','high')])
