"""Public, pinned HF research data. Only indexed acceleration/force trials. Never evaluate remote code."""
import subprocess,json,time,hashlib,shutil,sys,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
REPO='tamago117/cluster-haptic-texture-dataset'
SHA='b7c2fb70ed2d68219389478660f35c2cd49c69fb'
BASE='https://huggingface.co/'
def get(url,limit):
    for n in range(3):
        r=subprocess.run(['curl.exe','--silent','--show-error','--location','--proto','=https','--proto-redir','=https','--connect-timeout','10','--max-time','45','--max-filesize',str(limit),'--write-out','%{http_code}',url],capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=49)
        status=r.stdout[-3:]
        if status in [b'403',b'401',b'404',b'429']:raise PermissionError(str(status))
        if r.returncode==0 and status==b'200':return r.stdout[:-3]
        time.sleep(2+5*n)
    raise OSError('transfer incomplete, status '+repr(status))
def index(k,i):
    p=Path('data/index')/f'{k}_{i}.json'
    if p.exists():b=p.read_bytes()
    elif i==0 and k=='accel':b=Path('docs/hf0.json').read_bytes()
    else:b=get(BASE+'api/datasets/'+REPO+'/tree/'+SHA+'/sensor_data/'+k+'/'+str(i),350000)
    v=json.loads(b)
    rows={r['path']:r for r in v}
    assert len(v)==len(rows) and 1<=len(v)<=400
    if not p.exists():
        with p.open('xb')as f:f.write(b)
    return rows
def fetch(item):
    path,size,digest=item
    fn=Path('data')/path
    if fn.exists():b=fn.read_bytes()
    else:b=get(BASE+'datasets/'+REPO+'/resolve/'+SHA+'/'+path,size+2048)
    assert len(b)==size and hashlib.sha256(b).hexdigest()==digest and b[:4]==b[-4:]==b'PAR1',path
    if not fn.exists():
        fn.parent.mkdir(exist_ok=True,parents=True)
        with fn.open('xb')as f:f.write(b)
    return size
def main():
    assert json.loads(Path('docs/hf_info.json').read_bytes())['sha']==SHA
    ids=sorted(int(r['path'].split('/')[-1])for r in json.loads(Path('docs/hf_ids.json').read_bytes()))
    assert ids==list(range(118))
    manifest=[];bytes_done=0;start=time.monotonic()
    count=int(sys.argv[1])if len(sys.argv)>1 else len(ids)
    with ThreadPoolExecutor(2)as pool:
        for i in ids[:count]:
            assert shutil.disk_usage('.').free>750_000_000
            dirs=['accel','force'];tables=list(pool.map(lambda k:index(k,i),dirs))
            chunk=[]
            for k,meta in zip(dirs,tables):
                for direction in ([0,90,45,135]if k=='accel'else [45,135]):
                    for repeat in (0,1):
                        path=f'sensor_data/{k}/{i}/{i}_{direction}_40_500_{repeat}.parquet'
                        if path not in meta:raise ValueError('missing '+path)
                        row=meta[path]
                        digest=row['lfs']['oid'];size=int(row['size'])
                        assert re.fullmatch('[a-f0-9]{64}',digest)and 0<size<1000000
                        chunk.append((path,size,digest))
            bytes_done+=sum(pool.map(fetch,chunk))
            manifest.extend(chunk)
            print('verified textures',i+1,'members',len(manifest),'bytes',bytes_done,'seconds',round(time.monotonic()-start,1),flush=True)
    if len(manifest)==1416:
        assert len({r[0]for r in manifest})==1416
        out=Path('docs/files.sha256')
        payload=''.join(d+'  data/'+p+'\n'for p,s,d in manifest).encode()
        if out.exists():assert out.read_bytes()==payload
        else:
            with out.open('xb')as f:f.write(payload)
        print('PASS 1416 verified files, unique hashes',len(set(d for p,s,d in manifest)))
if __name__=='__main__':main()
