"""Offline checksum verification and paired-summary audit. No PyTorch required."""
from core import *
import re
def main():
    actual={}
    for f in Path('docs').glob('*.sha256'):
        for line in f.read_text(encoding='ascii').splitlines():
            h,p=line.split('  ')
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    for f in Path('logs').glob('*.out'):
        for h,p in re.findall('([a-f0-9]{64})  (results/[^\\s]+)',f.read_text(encoding='utf8')):
            if p.endswith('.pt'):continue
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
            actual[p]=h
    expected={p.as_posix() for p in Path('results').glob('*')if p.suffix in ('.csv','.npz')}
    assert set(actual)==expected,(set(actual)-expected,expected-set(actual))
    print('PASS remote outputs',len(expected))
    for src,dst,group,measures in [
     ('purchases','purchase_summary',['task','rule','price'],'cost rate stop always random gross fixed broken unchanged introduced recovered'),
     ('writer_detail','writer_summary',['task','method'],'cost mismatch vary_mass vary_setting interaction mass_component setting_component'),
     ('pairs_detail','pairs_by_surface',['task','method','pair'],'cost swapped augmented table mse table_mse order_num magnitude flip flip_total'),
     ('pairs_by_surface','pairs_summary',['task','method'],'cost swapped augmented table mse_ratio order_error order_acc swap_gain')]:
        table=read('results/'+src+'.csv');out=read('results/'+dst+'.csv');idx=lambda r:tuple(r[k]for k in group)
        v=defaultdict(list)
        for row in table:v[idx(row)].append([float(row[k])for k in measures.split()])
        for row in out:
            a=np.array(v.pop(idx(row)))
            equal(np.mean(a,axis=0),np.array([float(row[k])for k in measures.split()]))
            if dst=='pairs_by_surface':
                for k,u,d in [('mse_ratio','mse','table_mse'),('order_error','order_num','magnitude')]:
                    equal(float(row[k]),float(row[u])/float(row[d]))
        assert not v
        print('PASS',dst,len(out))
    pair=read('results/pairs_by_surface.csv')
    for name in TASKS:
        q=[r for r in pair if r['task']==name and r['method']=='cross']
        gains=np.array([float(r['swapped'])-float(r['cost'])for r in q])
        agg=next(r for r in read('results/diagnostic.csv')if r['task']==name and r['group']=='all')
        equal(gains.mean(),float(agg['gain']));equal(gains.mean(),float(agg['saved'])-float(agg['lost']))
        assert (gains>1e-12).sum()==int(agg['swap_wins'])
        for name2 in ['cell','energy']:
            y=np.mean([float(r['cost'])for r in pair if r['task']==name and r['method']==name2])
            equal(y-float(agg['cost']),float(agg['vs_'+name2]))
    print('PASS swap, cell and energy decompositions')
if __name__=='__main__':main()
