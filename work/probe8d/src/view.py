"""Offline source of the companion interactive tables. Uses only verified CSV observations."""
import csv, collections, io
from pathlib import Path
from statistics import mean
def read(f):return list(csv.DictReader(open('results/'+f+'.csv')))
def avg(rows,key):return mean(float(r[key])for r in rows)
def fmt(key,x):return f'{x:.1%}' if key=='acc' else f'{x:.3f}'
cn=dict(empty='空',rice='米',gummies='软糖',vitamins='维生素',cornflakes='玉米片')
methods=dict(future='预测后半触觉',shuffle='打乱后半反馈',recon='重建前半触觉',pre='只读动作前',random='随机网络',delta='扣除基线再预测',delta_shuffle='扣除基线再打乱',latent='预测潜在表征',rank='预测峰值排序',weak='提供源类别配对',pca='前半均值 PCA',pre_pca='动作前均值 PCA',total='总读数统计',full='全通道均值',blank='空记忆')
variants=dict(original='原样',permute='打乱时间',mean='只保留均值',baseline='仅动作前')
def pair(r):return cn[r['left']]+' · '+cn[r['right']]
def table(head,items):
    return '<div class="wide"><table><thead><tr>'+''.join('<th>'+s+'</th>'for s in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+s+'</td>'for s in row)+'</tr>'for row in items)+'</tbody></table></div>'
def build():
    h=read('detail')
    data=read('intervene')
    gates=read('gates')
    page="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>跨动作的触觉记忆 · 08D</title><style>
body{background:#f3f5f3;color:#142d35;margin:0 auto;max-width:1100px;padding:5vw 3vw;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:clamp(26px,4vw,43px);line-height:1.2;margin:16px 0}h2{margin:28px 0 7px;font-size:20px}p{max-width:850px}small,a{color:#215e60}small{font-weight:650;letter-spacing:1px}summary{cursor:pointer;font-weight:600;padding:12px 0}
.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:right;padding:8px 10px;border-bottom:1px solid #e4e9e9}th{color:#61737a;background:#e7edeb}td:first-child,th:first-child{position:sticky;left:0;text-align:left;background:#f7f9f8}tr:first-child td{font-weight:700}tr:hover td{background:#e8f0f2}em,b{font-style:normal;display:block;padding:2px 7px;border-radius:4px;font-weight:600}em{color:#903a23;background:#faece4}b{color:#126153;background:#e0f2e9}section{display:none}input{accent-color:#096a62}label{display:inline-block;padding:8px 13px 8px 2px;font-weight:600;cursor:pointer}#a:checked~#match,#b:checked~#physical{display:block}footer{font-size:14px;border-top:1px solid #ccd8d6;padding-top:12px;margin-top:24px}
</style><small>具身智能　/　08D　/　真实记录复核</small><h1>换个动作，触觉记忆还能用吗？</h1>
<p>同一种容器，五种填充条件，两种动作。每次藏起两类，用余下三类训练。网络只读前半段触觉，写入八个数后冻结。主表仅含两类旋转记录在同一天取得的四对。四对共享类别，不能当作四次独立复现。</p>
<input type="radio" id="a" name="view" checked><label for="a">甲　跨动作找同类</label><input type="radio" id="b" name="view"><label for="b">乙　预测关节波动</label>"""
    for key,sid,txt,other in [('acc','match','查询与两个候选的动作不同，每类各一条候选。选对率越高越好，随机为 50%。','随机'),('norm','physical','预测同一次动作后半的七关节 effort 波动。均方误差已除以源方差，越低越好。空记忆预测源均值。','空记忆')]:
        page+='<section id="'+sid+'"><p>'+txt+' 绿色表示优于'+other+'，橙色表示较差。颜色不代表统计显著性。</p>'
        verdicts=[r for r in gates if r['metric']==key]
        page+='<h2>事前检验　'+('通过' if all(int(r['passed'])for r in verdicts)else '未通过')+'</h2>'
        def color(v,b):
            gain=(v-b)*(1 if key=='acc' else -1)
            k='b' if gain>1e-9 else 'em' if gain<-1e-9 else 'span'
            return '<'+k+'>'+fmt(key,v)+'</'+k+'>'
        for day,actions,title in [('same','01','四对主结果'),('same','0','仅上下晃动作为查询'),('same','1','仅旋转作为查询'),('split','01','六对跨日期诊断')]:
            sub=[r for r in h if r['day']==day and r['action']in actions]
            labels=list(dict.fromkeys(pair(r)for r in sub))
            cols=['平均',*labels]
            items=[]
            def values(m):
                return [avg([r for r in sub if r['method']==m and (i=='平均' or pair(r)==i)],key)for i in cols]
            base=values('blank')
            for m,name in methods.items():
                items.append([name,*[color(v,b)for v,b in zip(values(m),base)]])
            tb=table(['方法',*cols],items)
            if title=='四对主结果':page+=tb
            else:page+='<details><summary>'+title+'</summary>'+tb+'</details>'
        page+='<h2>只改查询一侧的感觉输入</h2><p>模型与另一侧候选不变。每列显示四对均值。洗牌保留每帧各触点的空间关系，重复均值去掉时间波动。仅动作前仍可能有承重线索。</p>'
        items=[]
        for method in dict.fromkeys(r['method']for r in data):
            vals=[avg([r for r in data if r['variant']==k and r['method']==method],key)for k in variants]
            items.append([methods[method],*[fmt(key,v)for v in vals]])
        page+=table(['方法',*variants.values()],items)
        page+='<details><summary>展开事前七项门槛</summary><p>均比较预测后半触觉与指定对照。正差为主方法更优。标记为逐对的项目须四对都胜出。</p>'
        items=[[methods[r['other']],'逐对' if r['rule']=='all'else '平均',r['wins']+'/4',fmt(key,float(r['delta'])),'通过' if int(r['passed'])else '未过']for r in verdicts]
        page+=table(['对照','要求','胜出','平均改善','判据'],items)+'</details></section>'
    page+='<footer>数据源　<a href="https://zenodo.org/records/6372438">Prabhakar、Billard、Reber，2021</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · 从原记录抽样并计算。<br>填充条件和采集顺序可能混杂。未做真机闭环试验，本页所有数据均离线内嵌。</footer></html>'
    return page
if __name__=='__main__':
    import sys
    p=Path(sys.argv[1]if len(sys.argv)>1 else 'results/08d.html')
    with p.open('x',encoding='utf-8')as f:f.write(build())
