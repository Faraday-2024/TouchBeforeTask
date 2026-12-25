"""Read the specified public ROS 1 bag V2 stream. No files from the archive are executed."""
from pathlib import Path
from download import fn,n,width,check
import struct,io,zipfile,sys
class Ranges(io.RawIOBase):
    def __init__(self,probe=False):
        self.offset=0;self.probe=probe
        self.block=-1;self.cached=None
    def tell(self):return self.offset
    def seekable(self):return True
    def readable(self):return True
    def seek(self,x,whence=0):
        self.offset=(0,self.offset,n)[whence]+x
        assert self.offset>=0
        return self.offset
    def read(self,num=-1):
        out=[]
        if num<0:num=n-self.offset
        while num>0 and self.offset<n:
            i=self.offset
            if self.probe and i>=795822940:
                buf=Path('data/central.bin').read_bytes();idx=i-795822940
            elif self.probe:
                buf=Path('data/initial.bin').read_bytes();idx=i
            else:
                a=(i//width)*width
                if self.block!=a:
                    self.cached=fn(a).read_bytes()
                    self.block=a
                buf=self.cached;idx=i-a
            take=min(num,len(buf)-idx)
            if take<=0:raise IOError('missing source range')
            out.append(buf[idx:idx+take])
            num-=take;self.offset+=take
        return b''.join(out)
def files(z):
    return [x for x in z.infolist()if x.filename.startswith('annotated_bags_mml/')and x.filename.endswith('.bag')]
def uint(d,off=0):
    return struct.unpack_from('<I',d,off)[0]
def fields(d):
    out={};off=0
    while off<len(d):
        size=uint(d,off);off+=4
        k,v=bytes(d[off:off+size]).split(b'=',1)
        out[k.decode()]=v
        off+=size
    assert off==len(d)
    return out
def entries(buf,i):
    while i<len(buf):
        hlen=uint(buf,i);i+=4
        h=fields(buf[i:i+hlen]);i+=hlen
        size=uint(buf,i);i+=4
        yield h,buf[i:i+size]
        i+=size
    assert i==len(buf)
def records(buf):
    assert bytes(buf[:13])==b'#ROSBAG V2.0\n'
    for h,d in entries(memoryview(buf),13):
        op=h['op'][0]
        if op==5:
            assert h['compression']==b'none',h['compression']
            yield from entries(d,0)
        elif op==7:yield h,d
def inspect(buf):
    seen=set();t={};c={}
    for h,d in records(buf):
        k=uint(h['conn'])
        if h['op'][0]==7:
            info=fields(d)
            if k not in seen:
                seen.add(k)
                print('TOPIC',k,h['topic'],info['type'],info['message_definition'].decode(errors='ignore')[:230])
        else:
            c[k]=c.get(k,0)+1
            if k not in t:t[k]=[len(d),bytes(d[:70])]
    for k in c:print('count',k,c[k],t[k])
if __name__=='__main__':
    with zipfile.ZipFile(Ranges(probe=True))as z:
        a=files(z);print(len(a),a[0].filename)
        inspect(z.read(a[0]))
