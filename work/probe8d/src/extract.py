"""Memory bounded ROS1 reader. Preserve nearest time samples of every scalar of the tactile and robot joint messages."""
import numpy as np, csv, time, hashlib, os
from raw import *
from download import blocks
def joint(d):
    off=16+uint(d,12)
    j=uint(d,off);off+=4
    assert j==7
    for _ in range(j):off+=uint(d,off)+4
    axes=[]
    for i in range(3):
        a=uint(d,off);off+=4
        assert a==7
        axes.append(np.frombuffer(d,'<f8',a,off));off+=8*a
    assert off==len(d)
    return np.stack(axes)
def nearest(t,q):
    t=np.array(t,dtype=np.float64)
    assert t[0]<q[0] and t[-1]>q[-1] and np.all(np.diff(t)>=0)
    r=t.searchsorted(q)
    m=r-((q-t[r-1])<(t[r]-q))
    return m,t[m]-q
def parse(b):
    topics={};phase=[];ts=[];xs=[];jt=[];js=[]
    for h,d in records(b):
        k=uint(h['conn'])
        if h['op'][0]==7:
            topics[k]=h['topic'].decode()
            continue
        name=topics[k]
        p,nsec=struct.unpack('<II',h['time'])
        t=p+1e-9*nsec
        if name=='/trialInfo' and len(d)<60:phase.append((bytes(d[4:]).decode(),t))
        if name=='/tekscan/frame':
            assert uint(d)==0 and uint(d,4)==0 and uint(d,8)==2944 and len(d)==12+2944*8
            ts.append(t);xs.append(np.frombuffer(d[12:],'<f8'))
        if name=='/iiwa/joint_states':
            jt.append(t);js.append(joint(d))
    assert phase[0][0]=='PAUSE' and phase[-1][0]=='STOP' and {x[0]for x in phase[1:-1]}=={'SHAKE'},phase
    t0,t1=phase[1][1],phase[-1][1]
    q=t0+np.r_[np.linspace(-.40,-.04,16),np.linspace(.1,t1-t0-.1,128)]
    ix,dt=nearest(ts,q);ij,dj=nearest(jt,q)
    x=np.stack([xs[i] for i in ix]).astype('<f4')
    j=np.stack([js[i] for i in ij]).astype('<f4')
    assert x.shape==(144,2944) and j.shape==(144,3,7)
    assert np.isfinite(x).all() and np.isfinite(j).all()
    mask=np.flatnonzero(x).astype('i')
    arr=dict(index=mask,value=x.ravel()[mask],joint=j,offset=np.stack([dt,dj]).astype('f'))
    meta=dict(start=round(t0,6),seconds=round(t1-t0,6),touch_n=len(xs),joint_n=len(jt),pulses=len(phase)-2,
              touch_ms=round(abs(dt).max()*1000,3),joint_ms=round(abs(dj).max()*1000,3),
              touch_unique=len(set(ix)),joint_unique=len(set(ij)),active=int((x!=0).any(0).sum()),
              lo=float(x.min()),hi=float(x.max()),touch_sha=hashlib.sha256(x.tobytes()).hexdigest())
    return arr,meta
def present(a):
    f=fn(a)
    return f.exists() and f.stat().st_size==min(width,n-a)
def main():
    streaming=not all(present(a)for a,b in blocks())
    out=Path('data/real.npz')
    assert not out.exists()
    arrays={};rows=[];start=time.monotonic()
    with zipfile.ZipFile(Ranges(streaming))as z:
        if streaming:z.fp=Ranges()
        entries=files(z)
        assert len(entries)==300 and len(set(o.filename for o in entries))==300
        for i,obj in enumerate(entries):
            for a in range(obj.header_offset//width*width,min(n,obj.header_offset+obj.compress_size+256),width):
                while not present(a):
                    if time.monotonic()-start>1300:raise TimeoutError(a)
                    time.sleep(2)
            date,action,content,trial=Path(obj.filename).stem.split('_')
            try:arr,meta=parse(z.read(obj))
            except BaseException:
                print('FAIL',obj.filename);raise
            for k,v in arr.items():arrays[k+str(i)]=v
            rows.append(dict(id=i,filename=obj.filename,date=date,action=action,content=content,trial=int(trial),crc=obj.CRC,**meta))
            if i%20==0:print('parsed',i+1,round(time.monotonic()-start,1),flush=True)
    check()
    with zipfile.ZipFile(Ranges()) as z:
        assert [(o.filename,o.header_offset,o.CRC,o.file_size)for o in files(z)]==[(o.filename,o.header_offset,o.CRC,o.file_size)for o in entries]
    with Path('data/trials.csv').open('x',newline='')as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    np.savez_compressed(out,**arrays)
    print('unique',len(set(x['touch_sha']for x in rows)),len(set(x['start']for x in rows)))
    for k in ['seconds','touch_ms','joint_ms','touch_unique','joint_unique','active','lo','hi']:
        print(k,np.quantile([x[k]for x in rows],[0,.5,1]))
    print('size',out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':main()
