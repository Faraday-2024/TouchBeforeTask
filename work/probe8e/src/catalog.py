"""Index a public ZIP by the central directory alone. No extraction and no signal lookup."""
import zipfile, io, csv, json, collections
from pathlib import Path
record=json.loads(Path('docs/z17572045.json').read_text('utf8'))
file=record['files'][0];size=file['size']
class Tail(io.RawIOBase):
    def __init__(self):
        self.d=Path('data/fera_tail.bin').read_bytes()
        self.i=0
    def tell(self):return self.i
    def seek(self,k,w=0):
        self.i=[0,self.i,size][w]+k
        return self.i
    def read(self,n=-1):
        if n<0:n=size-self.i
        start=self.i+len(self.d)-size
        assert start>=0
        self.i+=n
        return self.d[start:start+n]
with zipfile.ZipFile(Tail())as z:
    files=z.infolist()
    print(len(files),collections.Counter(Path(e.filename).suffix for e in files).most_common(8))
    entries=[m for m in files if m.filename.lower().endswith('.npy')]
    for m in entries[:4]:print(m.filename,m.header_offset,m.compress_size,m.file_size)
    print('npy',len(entries),sum(m.compress_size for m in entries),sum(m.file_size for m in entries))
    print('compression',set(m.compress_type for m in entries))
    print('other',[m.filename for m in files if not m.filename.endswith(('.npy','.html','/'))][:10])
    with open('docs/fera_index.csv','x',newline='',encoding='utf8')as out:
        w=csv.writer(out);w.writerow(['name','header','compressed','raw','format','crc'])
        for m in entries:w.writerow([m.filename,m.header_offset,m.compress_size,m.file_size,m.compress_type,m.CRC])
