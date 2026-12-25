"""All thresholds are chosen before any held task demonstration is generated."""
from shared import *
GRID=[0.,.03,.05,.1,.2,.3,.4,.6,.8,1.,1.25,1.5,2.,3.,10000.]
WEAK=[0.,.10,.20,.35,.50,.65,.80,1.,1.20,10000.]
SCALE=[0.,.25,.5,.75,1.,1.25,1.5,2.]
def pick_simple(gap,amp,loss):
    tab=[]
    for g in GRID:
        for w in [None]+WEAK:
            a=simple(gap,amp,g,w)
            tab.append([g,-1 if w is None else w,pulled(loss,a).mean(),count[a].mean()])
    tab=np.array(tab)
    coef=[]
    for cost in price:
        threshold=[]
        for mask in [tab[:,1]==-1,tab[:,1]>=0]:
            test=tab[mask]
            q=test[:,2]+cost*test[:,3]
            threshold+=list(test[q.argmin(),:2])
        coef.append([threshold[0],*threshold[2:]])
    return np.asarray(coef)
def main():
    trained=dict(np.load('results/actors.npz'))
    va=dict(np.load('results/validation.npz'))
    records=[]
    for i,key in enumerate(trained['names']):
        model={k:v[i]for k,v in trained.items()if k!='names'}
        loss=va['loss'][i]
        gain=net(model,va['x'][i])
        coeffs=pick_simple(va['gap'][i],va['amp'],loss)
        arr=[]
        for j,c in enumerate(price):
            val=loss+c*count
            scores=[pulled(val,select(gain,s,c)).mean()for s in SCALE]
            scale=SCALE[int(np.argmin(scores))]
            arr.append([scale,*coeffs[j]])
        records.append(arr)
    np.save('results/calibration.npy',np.array(records))
    print('parameters',np.shape(records))
if __name__=='__main__':main()
