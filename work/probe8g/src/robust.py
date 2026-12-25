"""Exploratory, after the paired result. No fitting of deployable decisions."""
from core import *
def main():
    a=load('results/pairs_predictions.npz')['data']
    ids=read('results/pairs_index.csv');lookup={(int(r['fold']),int(r['seed']),int(r['first']),r['method']):i for i,r in enumerate(ids)}
    rows=[];diagnosis=[]
    for j,task in enumerate(TASKS):
        v=[r for r in ids if r['method']=='cross']
        out=[]
        for h in v:
            f,s,u=[int(h[k])for k in ['fold','seed','first']]
            y,p,tab,aug=a[lookup[f,s,u,'cross'],:,j,:].T
            e=penalty(y,p);swapped=penalty(y,np.roll(p,24))
            cell=penalty(y,a[lookup[f,s,u,'cell'],:,j,1])
            energy=penalty(y,a[lookup[f,0,u,'energy'],:,j,1])
            delta=swapped-e
            out.append(np.stack([e,swapped,delta,delta>0,delta<0,np.maximum(delta,0),np.maximum(-delta,0),cell-e,energy-e,
                     (y-tab)**2,(aug-tab)**2,(y-tab)*(aug-tab)],1))
        out=np.stack(out)
        ix=np.arange(48)%24
        masks=[('all','all',np.ones(len(v),bool),np.ones(48,bool))]
        ones=np.ones(48,bool);allv=np.ones(len(v),bool)
        for key in ['seed','pair','fold']:
            names=np.array([r[key] if key!='fold' else r['option0']+'+'+r['option1'] for r in v])
            for n in sorted(set(names)):
                masks.append((key,n,names==n,ones))
                if key=='fold':masks.append(('omit_motion',n,names!=n,ones))
        for surf in sorted({r[k]for k in ['left','right']for r in v}):
            masks.append(('omit_surface',surf,np.array([surf not in [r['left'],r['right']]for r in v]),ones))
        for m,name in enumerate(sorted(set(int(r['mass'])for r in read('data/trials.csv')))):
            masks.append(('mass',str(name),allv,ix//4==m))
        for d,n in enumerate(['low','medium','high','max']):masks.append(('setting',n,allv,ix%4==d))
        for grp,n,mask1,mask2 in masks:
            block=out[mask1][:,mask2]
            v0=block.mean((0,1))
            pair=np.array([r['pair'] for r in v])[mask1]
            pairmeans=np.array([block[pair==q].mean((0,1)) for q in sorted(set(pair))])
            row=dict(task=task,group=grp,name=n,pairs=len(pairmeans))
            for k,tag in [(2,'swap'),(7,'cell'),(8,'energy')]:row[tag+'_wins']=int((pairmeans[:,k]>1e-12).sum())
            rows.append(dict(**row,**dict(zip(['cost','swapped','gain','benefit_rate','harm_rate','saved','lost','vs_cell','vs_energy'],v0[:9]))))
            den,m2,cov=v0[9:]
            best=np.clip(cov/m2,0,1)if m2>0 else 0
            mse=lambda t:(den+t*t*m2-2*t*cov)/den
            diagnosis.append(dict(**row,baseline=den,correction=m2,twice_alignment=2*cov,
                               full_mse_ratio=mse(1),posthoc_weight=best,posthoc_mse_ratio=mse(best)))
    save('results/diagnostic.csv',rows);save('results/diagnostic_mse.csv',diagnosis)
    for r in rows:
        if r['group']in ('all','fold','seed','setting'):print(r['task'],r['group'],r['name'],*[round(r[k],6) for k in ['gain','vs_cell','vs_energy','benefit_rate','harm_rate','swap_wins']])
if __name__=='__main__':main()
