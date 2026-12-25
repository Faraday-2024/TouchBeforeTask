from pathlib import Path
import zipfile, hashlib, sys
out=Path(sys.argv[1])
files=sorted([f for pattern in ['docs/*.md','docs/*.sha256','docs/*.json','docs/*.csv','src/*.py','src/*.html','src/*.cjs','*.sbatch','logs/*.out','logs/*.err','logs/*.txt','data/real.npz','data/trials.csv','data/hold.csv','data/hold.npz','results/*.csv','results/*.npz']for f in Path('.').glob(pattern) if f.is_file()])
assert all('..' not in f.parts for f in files)
sums={f.as_posix():hashlib.sha256(f.read_bytes()).hexdigest()for f in files}
with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
    for f in files:z.write(f,f.as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix=='.npz' else zipfile.ZIP_DEFLATED)
    z.writestr('SHA256SUMS',''.join(f'{s}  {k}\n'for k,s in sums.items()))
with zipfile.ZipFile(out)as z:
    assert z.testzip() is None
    assert len(z.infolist())==len(sums)+1
    for k,h in sums.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
print('verified',len(sums)+1,'items',out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
