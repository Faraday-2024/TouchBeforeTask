from readout import *
from summarize import reduce
from diagnose import coefficient
def main():
    _,a,y,t=meta()
    total=load()[:,16:].sum(2,dtype='d')
    b=total.reshape(300,16,8).mean(2)
    x=b[:,:8];base=x.mean(1,keepdims=True)
    obs=x-base
    goal=b[:,8:]-base
    rows=[]
    for g,s,q in groups(a,y,t):
        if g['case']=='both':continue
        truth=goal[q];ref=(truth[4:]**2).mean()
        # No bias from standardization leakage. Solve a separate seven-input task for each time slot.
        filled=np.empty((30,8))
        for i in range(8):
            temp=x.copy()
            temp[:,i]=0
            filled[:,i]=predict(temp,x[:,i],s,q)
        shape=filled-filled.mean(1,keepdims=True)
        p=predict(x,goal,s,q)
        def add(method,loss,w,labels):
            rows.append(dict(**g,method=method,labels=labels,mse=loss,ref=ref,ratio=loss/ref,weight=np.mean(w)))
        def score(w):return np.mean((np.array(w).reshape(-1,1)*p[4:]-truth[4:])**2)
        add('ridge',score(1),1.,0)
        pref=obs[s].mean(0,keepdims=True).repeat(26,axis=0)
        for key,z in [('ridge_mask',shape[4:]),('ridge_template',pref)]:
            w=coefficient(z,obs[q][4:],1)
            add(key,score(w),w,0)
        for k in [1,4]:
            w=coefficient(p[:k],truth[:k])
            add('ridge_gate'+str(k),score(w),w,k)
        en=np.square(p[:4]).sum(1)
        weights=coefficient(p[:4],truth[:4],1)
        which=en.argmax()
        add('ridge_buy',score(weights[which]),weights[which],1)
        add('ridge_uniform',np.mean([score(w)for w in weights]),weights,1)
    write('results/linear.csv',rows)
    out=reduce(rows,['case','method'],['ratio','weight','mse'])
    for r in out:print(r['case'],r['method'],round(r['ratio'],4),round(r['weight'],4))
if __name__=='__main__':main()
