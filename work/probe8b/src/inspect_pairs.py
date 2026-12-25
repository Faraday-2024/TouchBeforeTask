"""Export compact offline explorer. Summarize symmetric trials per independent pair."""
import numpy as np,json
from pathlib import Path
methods={'future':'预测三个动作后果','exact':'重复相同指令','canonical':'预测标准幅度','vary':'预测新的随机幅度','horizontal':'只学带载横拖','vertical':'只学按压与冲击','rank':'按练习代价训练','feedback':'回归练习得分','reconstruct':'重建接触记录','latent':'遮挡表征预测','mixedup':'打乱后果对应','shuffle':'打乱练习得分','random':'随机网络','pca8':'八维 PCA','raw':'完整原始时序','summary8':'手写统计','sensory':'只重建力和位置','commands':'只保留动作指令','blank':'空白记忆'}
data={'methods':methods,'groups':[]}
for fine in [False,True]:
    root='narrow' if fine else 'results'
    meta=np.load(('narrow'if fine else 'data')+'/keys.npz')['theta']
    ch=np.load(root+'/choice.npz')
    scores={}
    for name in methods:
        block=np.mean([ch[k] for k in ch.files if k.rsplit('_',1)[0]==name],axis=0)
        if not fine:block=block.mean(1)
        # integer twelfths preserve half-ties and 3 seeds x 2 roles
        values=(block[:,:2]*12).round().astype(int)
        assert np.allclose(values/12,block[:,:2])
        scores[name]=values
    for j in [0,1]:
        sub=slice(768*j,768*(j+1))
        gap=abs(meta[sub,0,j]-meta[sub,1,j])/[.76,1350][j]
        data['groups'].append(dict(gap=gap.tolist(),scores={k:v[sub].tolist()for k,v in scores.items()}))
page="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>当动作与物体给出相反线索 · 08B</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5ef;color:#192e32;font:16px/1.65 system-ui,'Microsoft Yahei',sans-serif}main{max-width:1020px;margin:0 auto;padding:35px 4%}header{font-weight:700;font-size:13px;color:#157765;letter-spacing:2px}h1{font-size:clamp(26px,4.6vw,42px);line-height:1.3;margin:14px 0 10px}h2{font-size:19px;margin:0 0 8px}p{margin:8px 0 16px}section{padding:22px;border-radius:15px;background:white;border:1px solid #daddd4;margin-top:16px}small{display:block;color:#4c6368;font-size:14px}.row{display:flex;gap:14px;align-items:center;flex-wrap:wrap}label{font-size:14px}select,button{font:inherit;border:1px solid #adc0ba;padding:8px 10px;background:#fff;color:inherit;border-radius:6px}button{cursor:pointer}button:hover{background:#e1f1ef}input{accent-color:#126b61;flex:1;min-width:130px}.tile{border-radius:8px;flex:1 1 160px;padding:12px;background:#f2f6f5}.tile b{display:block;font-size:28px;font-variant-numeric:tabular-nums}.warn{color:#b44826}.safe{color:#116a60}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:15px}th,td{padding:9px 6px;border-bottom:1px solid #e5e9e7;text-align:right}th:first-child,td:first-child{text-align:left}tr:last-child td{border:none}#sample{font-size:14px;color:#496566;margin:12px 0}.rail{display:flex;width:100%;height:17px;background:#e9efec;position:relative;margin:8px 0}.rail:after{content:'';position:absolute;width:1px;top:-3px;bottom:-3px;left:50%;background:#253d41}.fill{height:100%}output{font-weight:bold}#cut{width:63px}#subtitle{font-weight:600}#note{margin-top:16px} @media(max-width:640px){main{padding:22px 3%}section{padding:14px}td,th{font-size:13px;padding:7px 2px}.row{gap:8px}.tile b{font-size:24px}}
</style>
<main><header>具身记忆　/　08B　·　物理仿真</header>
<h1>动作相同，物体却不同</h1>
<p>一次查询，两条旧记录。正确记录来自同一物体，接触幅度却变了。干扰记录来自另一件物体，控制指令与查询完全一致。八维记忆会指向哪条记录？</p>
<section><div class="row"><label>训练方式　<select id="method"></select></label><label>唯一改变　<select id="kind"><option value="0">摩擦</option><option value="1">刚度</option></select></label></div>
<h2 style="margin-top:22px">两批互不重叠的新物体</h2>
<table><thead><tr><th>每组 768 对</th><th>冲突检索</th><th>两条旧指令相同</th></tr></thead><tbody id="overview"></tbody></table>
<small>最后一列让两条旧记录采用彼此相同的指令，消除干扰项在动作上的优势。正确率按物体对平均，盲选为 50%。</small></section>
<section><h2>把物体差异逐渐缩小</h2>
<div class="row"><select id="batch" aria-label="数据组"><option value="0">主试验</option><option value="1">独立近差复验</option></select><label for="range">差距上限</label><input id="range" type="range" min="1" max="100" value="10" step="1"><output id="cut"></output><button id="all">看全组</button></div><div id="sample"></div><div class="row" id="tiles"></div><small id="note">横条中的竖线代表盲选。滑块筛选仅供探索。差距按两块垫片的物理参数绝对差除以训练范围宽度计算，评分时才使用物理参数。</small></section>
<section><h2>看一个容易误解的地方</h2><p>在主试验里缩到 10% 会看到明显下降。研究者看到这批结果后，才把 10% 这个界限固定下来，换了一批新物体复验。两个样本保持分开。</p><small>网络采用三个独立种子。每个物体对交换两次角色，平局算一半。控制指令检索在冲突时必然选错，空白记忆始终平局。这里检验的是同一物体的识别，另有新动作后果和选择损失见报告。</small></section></main>
<script>
const d=__DATA__,el=id=>document.getElementById(id),fmt=x=>Number.isFinite(x)?(100*x).toFixed(1)+'%':'—'
for(const [k,v] of Object.entries(d.methods))el('method').add(new Option(v,k))
function avg(b,n){
 const g=d.groups[2*b + Number(el('kind').value)],v=g.scores[el('method').value]
 let s=0,x=0,y=0
 for(let j=0;j<768;j++)if(g.gap[j]<n/100){s++;x+=v[j][0];y+=v[j][1]}
 return [s,x/12/s,y/12/s]
}
function render(){
 const b=+el('batch').value, cap=b?10:100;el('range').max=cap
 let n=Math.min(+el('range').value,cap);el('range').value=n;el('cut').textContent=n+'%'
 el('overview').innerHTML=[0,1].map(i=>{let [s,x,y]=avg(i,100);return '<tr><td>'+(i?'独立近差复验':'主试验')+'</td><td><b>'+fmt(x)+'</b></td><td>'+fmt(y)+'</td></tr>'}).join('')
 const [s,x,y]=avg(b,n)
 el('sample').textContent='纳入 '+s+' 对，'+(+el('kind').value?'刚度差小于 '+(13.5*n).toFixed(1)+' N/m':'摩擦系数差小于 '+(.0076*n).toFixed(4))
 el('tiles').innerHTML=[x,y].map((v,j)=>'<div class="tile">'+(j?'两条旧指令相同':'干扰指令与查询相同')+'<b class="'+(v<.5?'warn':'safe')+'">'+fmt(v)+'</b><div class="rail"><div class="fill" style="background:'+(j?'#186e63':'#b85c36')+';width:'+(v?100*v:0)+'%"></div></div></div>').join('')
}
for(let name of ['method','kind','batch','range'])el(name).oninput=render
el('all').onclick=()=>{el('range').value=el('range').max;render()}
render()
</script></html>"""
with open('08b-interactive.html','x',encoding='utf8')as f:f.write(page.replace('__DATA__',json.dumps(data,separators=(',',':'),ensure_ascii=False)))
print('viewer',len(methods),len(data['groups']))
