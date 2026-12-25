"""Predefined paired scoring of closed-loop runs and four-arm local comparisons."""
from loop9 import *
N=40
def uniform(cases):return {k:1/len(cases) for k in cases}
PRESSURE={'stable':.15,'perm_s':.325,'perm_p':.325,'temp_s':.1,'temp_p':.1}
GROUPS={'primary':MAIN,'shift':SHIFT,'null':MAIN[:5],'temp':both('temp'),'perm':both('perm'),
        'full':both('r100'),'twice':both('twice'),'partial':both('r60'),'recover':both('temp')+both('twice')}
SETS={**GROUPS,**{c:[c] for c in MAIN+SHIFT}}
def bootstrap(n,seed):
    rng=np.random.default_rng(seed)
    w=np.empty((20001,n))
    w[0]=1.
    for i in range(1,len(w),250):
        j=rng.integers(0,n,(250,n))
        w[i:i+250]=np.bincount((j+np.arange(250)[:,None]*n).ravel(),minlength=250*n).reshape(250,n)
    return w
def interval(values):
    ok=np.isfinite(values)
    assert ok[0] and ok.sum()>=19000
    lo,hi=np.quantile(values[1:][ok[1:]],[.025,.975])
    return dict(diff=values[0],lo=lo,hi=hi)
def full(boot):
    raw=read('series')
    data=groups(raw,'policy')
    assert len(raw)==len(ALL)*N*len(MAIN+SHIFT)
    for (c,p),d in data.items():
        assert np.array_equal(d['rep'],np.arange(N))
        bill=PRICE*(d['task']+d['review']+d['buy']+d['add'])/T
        np.testing.assert_allclose(bill,d['fee'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(d['regret']+bill,d['loss'],atol=1e-12,rtol=0)
        if p in MESH+['learn','count','empty','timer']:
            np.testing.assert_array_equal(d['first9']>0,data[c,'learn']['first9']>0)
            np.testing.assert_array_equal(d['paid']+d['first9'],d['add'])
            assert (d['paid']+d['natural']<=d['decision9']).all()
        if p in ['joint','grid','map']:assert not d['add'].any()
    gp={label:uniform(cases) for label,cases in SETS.items()}
    gp['pressure']=PRESSURE
    names='loss fee regret task review buy add first9 decision9 authorized paid natural no_pair discard stale ever rev wrong mis anymis during lag never post'.split()
    out=[]
    pairs=[]
    for label,mix in gp.items():
        valid=names.copy()
        if 'stable' in mix:valid.remove('during')
        if any(c.startswith(('perm','stable')) for c in mix):
            valid=[f for f in valid if f not in ['post','lag','never']]
        val={}
        for name in ALL:
            v=val[name]={f:sum(w*data[c,name][f] for c,w in mix.items()) for f in valid}
            out.append(dict(group=label,policy=name,pairs=N,conditions=len(mix),
                         **{f:v[f].mean() if f in v else '' for f in names}))
        contrasts=[('learn',p) for p in ARMS if p!='learn']
        contrasts+=[('wait_discord','wait_keep'),('offer_discord','offer_keep'),('offer_discord','wait_discord'),
                ('offer_keep','wait_keep'),('wait_first','wait_keep'),('timer','wait_first')]
        for name,p in contrasts:
            for f in ['loss','regret','fee','paid','anymis','stale','lag','post']:
                if f not in valid:continue
                x=val[p][f]-val[name][f]
                pairs.append(dict(group=label,policy=name,ref=p,metric=f,**interval(boot@x/N),
                         wins=int((x>1.e-12).sum()),ties=int((np.abs(x)<=1.e-12).sum())))
        x=val['wait_discord']['loss']-val['offer_discord']['loss']-val['wait_keep']['loss']+val['offer_keep']['loss']
        pairs.append(dict(group=label,policy='interaction',ref='cross',metric='loss',
                           **interval(boot@x/N),wins=int((x>1.e-12).sum()),ties=int((np.abs(x)<=1.e-12).sum())))
    save('summary',out)
    save('paired',pairs)
    print(stamp(),len(raw),'full ledgers, common first trigger verified',flush=True)

def prepare(rows,params,baseline):
    x=array(rows,RICH)
    info={key:np.array([float(r[key]) for r in rows]) for key in rows[0] if key!='case'}
    a=info
    p=estimate(x,params['learn'])
    short=estimate(x,params['count'])
    a['pred']=p[:,0]
    a['gain_est']=p[:,1]
    a['brier']=(p[:,0]-a['change'])**2
    a['short_brier']=(short[:,0]-a['change'])**2
    a['flat_brier']=(baseline-a['change'])**2
    a['learn_on']=p[:,1]>0
    a['short_on']=short[:,1]>0
    a['empty_on']=~a['any_pair'].astype(bool)
    for key in ['learn','short','empty']:
        allow=a[key+'_on']
        a[key]=np.where(allow,a['offer_discord'],a['wait_discord'])
        a[key+'_paid']=allow*a['offer_paid']
    a['learn_keep']=np.where(a['learn_on'],a['offer_keep'],a['wait_keep'])
    a['learn_discard']=np.where(a['learn_on'],a['offer_discard'],a['wait_discard'])
    for k in ['wait','offer']:
        a[k+'_seen']=a[k+'_at']>=0
        a[k+'_natural']=a[k+'_seen']-a[k+'_paid']
        a[k+'_effect']=a[k+'_keep']-a[k+'_discord']
        a[k+'_vs_first']=a[k+'_first']-a[k+'_discord']
    a['fee_gain']=a['wait_discord_fee']-a['offer_discord_fee']
    a['regret_gain']=a['gain']-a['fee_gain']
    a['short_pred']=short[:,0]
    assert np.all((a['offer_paid']==1)|(a['gain']==0))
    return a
FIELDS=('wait_keep wait_discord wait_first wait_erase offer_keep offer_discord offer_first offer_erase '
        'wait_natural offer_natural wait_discard offer_discard offer_paid gain gain_keep interaction '
        'fee_gain regret_gain wait_effect offer_effect wait_vs_first offer_vs_first change changed_steps '
        'pred brier short_brier flat_brier gain_est learn_on learn_paid learn_discard learn learn_keep short short_paid empty empty_paid').split()
METRICS='gain gain_keep interaction fee_gain regret_gain wait_effect offer_effect wait_vs_first offer_vs_first'.split()
def extras(a):
    return dict(wait_minus_learn=a['wait_discord']-a['learn'],offer_minus_learn=a['offer_discord']-a['learn'],
       short_minus_learn=a['short']-a['learn'],empty_minus_learn=a['empty']-a['learn'],
       fixedplan_revision=a['learn_keep']-a['learn'],short_brier_gain=a['short_brier']-a['brier'],
       flat_brier_gain=a['flat_brier']-a['brier'])
def local(w,params,baseline):
    rows=read('test')
    a=prepare(rows,params,baseline)
    rep=a['rep'].astype(int)
    case=np.array([r['case'] for r in rows])
    summary=[]
    pairs=[]
    predictions=[]
    for i,r in enumerate(rows):
        predictions.append(dict(case=r['case'],rep=r['rep'],at=r['at'],
               **{k:float(a[k][i]) for k in ['pred','short_pred','gain_est','learn_on','short_on','learn_paid','learn','short','empty']}))
    def total(mask,val):
        return w@np.bincount(rep[mask],weights=val[mask].astype(float),minlength=N)
    ones=np.ones(len(rows))
    arrays={**{name:a[name] for name in METRICS},**extras(a)}
    for label,cases in SETS.items():
        mask=np.isin(case,cases)
        if not mask.any():continue
        m=total(mask,ones)
        if np.mean(m>0)<.96:continue
        s=dict(group=label,n=int(m[0]),**{f:a[f][mask].mean() for f in FIELDS})
        for name,v in arrays.items():
            num=total(mask,v)
            vals=np.divide(num,m,out=np.full(len(m),np.nan),where=m>0)
            pairs.append(dict(group=label,metric=name,**interval(vals)))
        shuffled_gain=np.zeros(len(w))
        for c in cases:
            for k in range(2):
                layer=(case==c)&(a['channel']==k)&(a['offer_paid']>0)
                if not layer.any():continue
                rate=total(layer,a['learn_on'])/np.maximum(1.,total(layer,ones))
                shuffled_gain+=rate*total(layer,a['gain'])
        diff=total(mask,a['wait_discord']-a['learn'])-shuffled_gain
        pairs.append(dict(group=label,metric='shuffle_minus_learn',
            **interval(np.divide(diff,m,out=np.full(len(m),np.nan),where=m>0))))
        s['shuffle']=s['wait_discord']-shuffled_gain[0]/m[0]
        summary.append(s)
    save('predictions',predictions)
    save('local',summary)
    save('local_paired',pairs)
    print(stamp(),len(rows),'four-arm windows, matched paid counts and causal contrasts',flush=True)
def recovery(params,baseline):
    rows=read('paired_worlds')
    parts={k:[r for r in rows if r['case']==k] for k in CATS}
    assert len({tuple(r['rep'] for r in v) for v in parts.values()})==1
    d={k:prepare(v,params,baseline) for k,v in parts.items()}
    n=len(parts['stay'])
    w=bootstrap(n,947221)/n
    mixes={c:{c:1} for c in CATS}
    mixes['even']=uniform(CATS)
    mixes['rare']=dict(zip(CATS,[.7,.1,.1,.1]))
    out=[]
    pairs=[]
    for label,mix in mixes.items():
        u={f:sum(wt*d[key][f] for key,wt in mix.items()) for f in FIELDS}
        out.append(dict(group=label,n=n,**{f:v.mean() for f,v in u.items()}))
        checks={**{k:u[k] for k in METRICS},**extras(u)}
        vals=w@np.column_stack(list(checks.values()))
        for i,key in enumerate(checks):
            pairs.append(dict(group=label,metric=key,**interval(vals[:,i])))
    save('recovery',out)
    save('recovery_paired',pairs)
    print(stamp(),n,'histories each have all four subsequent worlds',flush=True)
def main():
    tr=read('train')
    params,coef=model_fit(tr)
    for a,b in zip(coef,read('models'),strict=True):assert {k:str(v) for k,v in a.items()}==b
    baseline=array(tr,['change']).mean()
    w=bootstrap(N,932707)
    full(w)
    local(w,params,baseline)
    recovery(params,baseline)
if __name__=='__main__':execute('score9',main)

