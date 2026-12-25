"""Read numbers only from the FERA layout. No objects are reconstructed and no callables are loaded."""
from pathlib import Path
import numpy as np
import pickletools,struct,zlib
def read_numbers(buf):
    if len(buf)>2_000_000 or not buf.startswith(b'\x93NUMPY\x01\x00'):raise ValueError('unexpected container')
    n=10+int.from_bytes(buf[8:10],'little')
    if n>1024 or b"'|O'" not in buf[10:n]:raise ValueError('unexpected header')
    keys=['TCPPose','raw_wrench','pressure_in','suction','kgf']
    ops=list(pickletools.genops(buf[n:]))
    strings=[v for k,v,j in ops if 'UNICODE' in k.name]
    assert strings[-8:]==['T','TCPPose','f8','<','raw_wrench','pressure_in','suction','kgf']
    times=[v for k,v,j in ops if k.name=='BINFLOAT']
    result={'T':np.array(times,dtype='d')}
    where=[i for i,(k,v,j)in enumerate(ops)if k.name=='SHORT_BINUNICODE'and v in keys]
    assert len(where)==5
    for r,i in enumerate(where):
        name=keys[r]
        block=[(k.name,v)for k,v,j in ops[i:where[r+1]if r<4 else None] if k.name not in ['MEMOIZE','FRAME']]
        assert block[0][1]==name
        mark=next(j for j,p in enumerate(block)if p[0]=='MARK')
        assert block[mark+1]==('BININT1',1)
        nr=block[mark+2][1];nc=6 if r<2 else 1
        assert type(nr)==int and 100<=nr<=16000
        if nc==6:assert block[mark+3:mark+5]==[('BININT1',6),('TUPLE2',None)]
        else:assert block[mark+3][0]=='TUPLE1'
        if r>0:assert ('BINGET',28)in block
        idx=[j for j,(op,v)in enumerate(block)if op=='BINBYTES']
        assert len(idx)==1 and block[idx[0]-1][0]=='NEWFALSE'
        data=block[idx[0]][1]
        assert len(data)==8*nr*nc
        result[name]=np.frombuffer(data,dtype='<f8').reshape(nr,nc)
    assert len({len(result[k])for k in keys})==1
    assert abs(len(result['T'])-len(result['TCPPose']))<=1
    return result
if __name__=='__main__':
    # Only the non-primary header trial is used for this layout test.
    sample=Path('../probe8e/data/fera_header.bin').read_bytes()
    offset=30+sum(struct.unpack_from('<HH',sample,26))
    raw=zlib.decompress(sample[offset:offset+104855],-15)
    print({name:x.shape for name,x in read_numbers(raw).items()})
