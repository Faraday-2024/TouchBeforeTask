"""Lock choices. The command path and two first memories are the only inputs for a test pair."""
from shared import *
def run():
    calibration=np.load('results/calibration.npy')
    actors=dict(np.load('results/actors.npz'))
    demo=np.load('data/demo.npy')
    initial=load('seen')
    cmd,amp=directions()
    outputs={};forecasts={};values={}
    for i,name in enumerate(actors['names']):
        key,mode=name.split('__')
        z,beta,center,m,s=fit(initial[key],demo)
        x,gap=posterior(z[S:],cmd[S:],beta,center,mode)
        model={k:v[i]for k,v in actors.items()if k!='names'}
        gain=net(model,x)
        assert np.isfinite(gain).all()
        values[name]=gain
        choices=[];margin=[];rule=[]
        for j,c in enumerate(price):
            scale,thr,t,w=calibration[i,j]
            choices.append(select(gain,scale,c))
            if mode=='full':
                margin.append(simple(gap,amp[S:],thr))
                rule.append(simple(gap,amp[S:],t,w))
        outputs[name]=np.asarray(choices,'u1')
        if mode=='full':
            outputs[key+'__margin']=np.asarray(margin,'u1')
            outputs[key+'__weak']=np.asarray(rule,'u1')
            forecasts[key]=(z[S:]-center)@beta
    assert len(outputs)==144
    for k,v in outputs.items():assert v.shape==(5,B,2) and v.max()<=7,k
    np.savez_compressed('results/locked.npz',**outputs)
    np.savez('results/forecast.npz',**forecasts)
    np.savez('results/gains.npz',**values)
    print('locked',len(outputs),'action tables before held-out outcomes')
if __name__=='__main__':run()
