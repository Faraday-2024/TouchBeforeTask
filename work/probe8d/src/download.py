"""Fetch the single public CC BY 4.0 deposit in resumable byte ranges. Keep bytes in offset order."""
from pathlib import Path
import urllib.request as u,hashlib,time,concurrent.futures,json,sys
url='https://zenodo.org/api/records/6372438/files/annotated_bags_mml.zip/content'
n=795903546
base=Path('data/ranges')
width=16*2**20
def blocks():return [(i,min(n,i+width)) for i in range(0,n,width)]
def fn(a):return base/(str(a)+'.bin')
def get(ab):
    a,b=ab;p=fn(a)
    if p.exists()and p.stat().st_size==b-a:return
    for j in range(4):
        try:
            t=time.monotonic()
            req=u.Request(url,headers={'Range':'bytes=%s-%s'%(a,b-1)})
            with u.urlopen(req,timeout=110)as r:
                assert r.status==206 and r.headers['Content-Range']==f'bytes {a}-{b-1}/{n}',(r.status,r.headers.get('Content-Range'))
                result=r.read(b-a)
                assert len(result)==b-a,len(result)
            with p.open('xb')as w:w.write(result)
            print(a,b,round(time.monotonic()-t,1),flush=True)
            return
        except Exception as e:
            print('retry',a,j,repr(e),flush=True)
            if getattr(e,'code',0) in [401,403,404]:raise
            time.sleep(5*(j+1))
    raise RuntimeError(a)
def check():
    md=hashlib.md5();sha=hashlib.sha256()
    for a,b in blocks():
        d=fn(a).read_bytes()
        assert len(d)==b-a
        md.update(d);sha.update(d)
    assert md.hexdigest()=='60ac6f12924764dc813977c053934c98'
    print('verified',md.hexdigest(),sha.hexdigest(),flush=True)
if __name__=='__main__':
    base.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3)as exe:
        futures=[exe.submit(get,p) for p in blocks()]
        for f in concurrent.futures.as_completed(futures):f.result()
    check()
