"""Public Zenodo deposit. Only the annotated archive. No ROS executables."""
import hashlib,json,urllib.request,zipfile,time
from pathlib import Path
m=json.loads(Path('docs/zenodo.json').read_text(encoding='utf8'))
assert m['metadata']['license']['id']=='cc-by-4.0'
obj=next(f for f in m['files'] if f['key']=='annotated_bags_mml.zip')
URL=obj['links']['self']
assert URL=='https://zenodo.org/api/records/6372438/files/annotated_bags_mml.zip/content'
f=Path('data/annotated_bags_mml.zip')
def run():
    if not f.exists():
        start=time.time()
        tmp=Path('data/zenodo.part')
        with urllib.request.urlopen(URL,timeout=60)as r,tmp.open('xb')as w:
            print('response',r.status,r.headers.get('Content-Type'),r.headers.get('Content-Length'))
            while True:
                a=r.read(1024**2)
                if not a:break
                w.write(a)
                if w.tell()%(32*1024**2)==0:print('MiB',w.tell()>>20,'s',round(time.time()-start,1),flush=True)
        assert tmp.stat().st_size==obj['size'],tmp.stat().st_size
        tmp.rename(f)
    digest=hashlib.md5();sha=hashlib.sha256()
    with f.open('rb')as src:
        for part in iter(lambda:src.read(1024**2),b''):digest.update(part);sha.update(part)
    assert f.stat().st_size==obj['size'] and 'md5:'+digest.hexdigest()==obj['checksum']
    print('verified',digest.hexdigest(),sha.hexdigest())
    with zipfile.ZipFile(f)as z:
        a=[v for v in z.infolist()if v.filename.endswith('.bag') and not v.filename.split('/')[-1].startswith('._')]
        print('bag count',len(a),'sample',[(i.filename,i.file_size)for i in a[:3]])
        assert len(a)==300
if __name__=='__main__':run()
