"""Retrieve the selected deflate members without ever unpickling .npy or reading the embedded HTML."""
import csv, concurrent.futures, collections, hashlib, itertools, json, os, struct, subprocess, sys, time, zlib
from pathlib import Path
URL='https://zenodo.org/api/records/17572045/files/fera_piab.zip/content'
def wanted():
    rows=list(csv.DictReader(open('docs/fera_index.csv',encoding='utf8')))
    assert len(rows)==len(set(r['name']for r in rows))==645
    keys=[Path(r['name']).stem.split('_')for r in rows]
    counts=collections.Counter(k[0] for k in keys)
    complete=sorted(s for s,c in counts.items()if c==96)
    assert len(complete)==5
    tab=[(i,r)for i,r in enumerate(rows) if keys[i][0]in complete]
    assert len(tab)==len({tuple(keys[i][j]for j in [0,1,2,5])for i,r in tab})==480
    print('selected',len(tab),complete,'compressed bytes',sum(int(r['compressed'])for i,r in tab),flush=True)
    return tab
def raw(path,r):
    buf=path.read_bytes()
    assert len(buf)==int(r['compressed'])
    content=zlib.decompress(buf,-15)
    assert len(content)==int(r['raw']) and zlib.crc32(content)==int(r['crc'])
    assert content.startswith(b'\x93NUMPY')
    return content
def get(row):
    i,r=row
    f=Path('data/ranges')/f'{i:04d}.deflate'
    if f.exists():
        raw(f,r);return 'present'
    offset=int(r['header']);size=int(r['compressed'])
    assert int(r['format'])==8 and 0<size<2000000
    limit=size+512
    cmd=['curl.exe','--silent','--show-error','--connect-timeout','14','--max-time','75','--max-filesize',str(limit),'--range',f'{offset}-{offset+limit-1}', '--write-out','%{http_code}',URL]
    why=''
    for attempt in range(3):
        try:
            o=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if o.stdout[-3:]in [b'401',b'403',b'404',b'429']:
                raise PermissionError(str(o.stdout[-3:]))
            buf=o.stdout[:-3]
            if o.returncode or o.stdout[-3:]!=b'206' or len(buf)!=limit:
                raise ValueError((o.returncode,o.stdout[-3:],len(buf),o.stderr[:90]))
            assert buf[:4]==b'PK\x03\x04' and struct.unpack_from('<H',buf,8)[0]==8
            n,ex=struct.unpack_from('<HH',buf,26)
            assert buf[30:30+n].decode('utf8')==r['name'] and n+ex+30<=512
            x=buf[30+n+ex:30+n+ex+size]
            v=zlib.decompress(x,-15)
            assert len(v)==int(r['raw']) and zlib.crc32(v)==int(r['crc'])and v.startswith(b'\x93NUMPY')
            with f.open('xb')as out:out.write(x)
            return 'ok'
        except (ValueError,subprocess.SubprocessError,AssertionError,zlib.error)as er:
            why=repr(er);time.sleep([3,8,15][attempt])
    print('failed record',i,why,flush=True);return 'fail'
def main():
    tab=wanted()
    if len(sys.argv)>1:tab=tab[:int(sys.argv[1])]
    at=time.monotonic()
    stats=collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
        for j in range(0,len(tab),10):
            stats.update(pool.map(get,tab[j:j+10]))
            print('progress',dict(stats),round(time.monotonic()-at,1),flush=True)
            if stats['fail']>=5:break
    assert stats['fail']==0 and sum(stats.values())==len(tab)
    print('CRC verified',len(tab))
if __name__=='__main__':main()
