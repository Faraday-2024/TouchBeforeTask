import hashlib
from pathlib import Path
paths=['docs/external.md','docs/secondary.md','docs/conventions.md','data/real.npz','data/trials.csv','src/external.py','src/shared.py','src/train.py','src/decide.py','external.sbatch','train.sbatch','decision.sbatch']
with open('docs/inputs.sha256','x',encoding='ascii',newline='\n')as f:
    for p in paths:print(hashlib.sha256(Path(p).read_bytes()).hexdigest(),p,sep='  ',file=f)
print('fixed',len(paths),'source, data and protocol files')
