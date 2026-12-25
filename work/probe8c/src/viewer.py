"""Offline, all 2048 fresh pairs. Selections are recorded choices, never inferred in the UI."""
import numpy as np,json,csv
from pathlib import Path
supported={'replay':'用新任务重估旧经验','direct':'直接沿用旧策略','directWeak':'幅度与预测差门槛','paths':'只给指令与任务系数','stop':'立即停止','both':'两件都补标准探测','prestandard':'起初就统一探测'}
summary={}
for row in csv.DictReader(open('reuse/summary.csv')):
    if row['method']in supported:
        summary[row['task']+row['price']+row['method']]=[float(row[k])for k in ('total','regret','extraMs')]
dec=np.load('reuse/decisions.npz')
truth=np.load('reuse/held.npy')
br=np.load('reuse/branches.npz')
first=np.load('reuse/first.npy',mmap_mode='r')
amp=(np.abs(first[:,:,:,4]).max(2)*1000).astype('d')
D=dict(names=supported,summary=summary,amp=amp.round(3).tolist(),truth=truth.round(9).tolist(),runs={},noise={})
swap=np.load('reuse/intervene.npz')
for k in br.files:
    seed=k.split('_')[1]
    gap=truth[:,0]-truth[:,1]
    D['noise'][seed]=swap[k].tolist()
    for m in supported:
        actions=dec[m+'__'+k]if m+'__'+k in dec else np.full((5,2048,2),7 if m in ['both','prestandard']else 0)
        ok=[]
        for a in actions:
            val=np.take_along_axis(br[k],a[:,:,None],axis=2)[:,:,0]
            assert not (val==0.).any()
            ok.append((val*gap>0).astype(int))
        code=actions+8*np.array(ok)
        D['runs'][seed+m]=[''.join('0123456789ABCDEF'[v] for v in r.ravel()) for r in code]
page="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>再摸哪一件，值不值得？ · 08C</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f6f4ed;color:#162e36;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif}main{max-width:1040px;margin:auto;padding:32px 4% 55px}header{color:#186b64;font-size:13px;letter-spacing:2px;font-weight:700}h1{font-size:clamp(28px,4.5vw,46px);margin:6px 0;line-height:1.4}h2{font-size:20px;margin:0 0 12px}section{background:#fffefa;border-radius:16px;border:1px solid #d7dfd8;padding:22px;margin:20px 0}p{margin:6px 0 12px}small{color:#4f6769;display:block;font-size:14px}.row{display:flex;align-items:end;gap:10px;flex-wrap:wrap}label{font-size:14px;display:grid;gap:4px}select,input,button{border:1px solid #b4c7c2;border-radius:7px;padding:7px 10px;background:white;color:inherit;font:inherit}button{cursor:pointer}button:hover{background:#d9eee6}input{width:84px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}.tile{padding:15px 12px;background:#e9f3ee;border-radius:10px}.tile b{font-size:clamp(19px,3vw,30px);display:block;color:#0c675e}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}td,th{padding:7px;border-bottom:1px solid #e4e7df;text-align:right}td:first-child,th:first-child{text-align:left}.pick{font-weight:650;background:#eff5ed}.bar{height:21px;display:flex;overflow:hidden;border-radius:4px;margin:10px 0}#legend{font-size:14px;display:flex;gap:6px 17px;flex-wrap:wrap;margin-bottom:15px}#legend span:before{content:'';background:var(--c);width:11px;height:11px;border-radius:3px;display:inline-block;margin-right:6px}.info{padding:14px;background:#f6f3ec;border-radius:10px;margin:15px 0}strong{color:#0b605c}.miss{color:#a03e23}.note{margin-top:14px} @media(max-width:650px){section{padding:14px}main{padding:20px 3%}.cards{gap:5px}.tile{padding:8px 5px;font-size:12px}td,th{font-size:12px;padding:7px 2px}}
</style>
<main><header>具身记忆　/　08C　·　MUJOCO 仿真</header>
<h1>再摸哪一件，值不值得？</h1>
<p>两件物体各有一条 160 毫秒的接触记录。系统可以停下来，也可以再付出一次或两次接触的代价。换任务或提高代价，观察它怎样分配测量。</p>
<section><div class="row">
<label>新任务<select id="goal"><option value="0">反向横扫 · 水平力积分更小</option><option value="1">竖向双脉冲 · 第二次压得更深</option></select></label>
<label>每次接触代价<select id="price"><option value="0">0.01</option><option value="1">0.02</option><option value="2" selected>0.04</option><option value="3">0.08</option><option value="4">0.16</option></select></label>
<label>补测策略<select id="method"></select></label></div>
<div class="cards" id="tiles"></div><h2>补测动作分布</h2>
<div class="bar" id="bar"></div><div id="legend"></div><small>同一批 2,048 对新物体，三个训练种子取平均。代价以该任务 64 件示范的标准差为单位。总损失等于选错损失加补测代价，越小越好。</small>
<table class="note"><thead><tr><th>方法</th><th>总损失</th><th>选错损失</th><th>额外毫秒</th></tr></thead><tbody id="compare"></tbody></table>
<small class="note">最后一行假设第一轮就能指定标准指令，改变了起始条件。其他方法都从同样已有的两条不统一记录出发。</small></section>
<section><h2>逐对核对 · 两个任务使用相同的首次记录</h2>
<div class="row"><label>物体对编号<input id="num" type="number" min="1" max="2048" value="1"></label><label>种子<select id="seed"><option>83</option><option>149</option><option>271</option></select></label><button id="next">下一对</button><button id="different">下一对换任务就改选的案例</button><button id="wrong">下一次选错</button></div>
<div class="info" id="commands"></div>
<table><thead><tr><th>任务</th><th>实际决策</th><th>左物体</th><th>右物体</th><th>选择结果</th></tr></thead><tbody id="detail"></tbody></table>
<small class="note">横扫单位 N·s，压入单位 mm。表中后果由模拟器在锁定补测后测得。选错按两者差距计损失。页面只展示已记录的决策，不在线重新训练。</small></section>
<section><h2>同一条指令，换一份感官反馈</h2>
<p>固定为重估旧经验、代价 0.04，只改变补测策略看到的传感器读数。最终选物体仍使用原始记录和实际购买的测量。</p>
<div id="swap" class="info"></div><small>这里显示当前案例和当前任务。横扫全组中，仅换噪声时 1.01% 改选，换物体后 44.19% 改选。注意“采取另一种补测”和“选错物体”的含义不同。</small></section></main>
<script>
const d=__DATA__,el=id=>document.getElementById(id),prices=['0.01','0.02','0.04','0.08','0.16'],tn=['sweep','pulse']
const labels=['停下','左件原样重做','右件原样重做','左件复现右指令','右件复现左指令','左件标准探测','右件标准探测','两件标准探测']
for(const [k,v] of Object.entries(d.names))el('method').add(new Option(v,k))
const state=()=>[+el('goal').value,+el('price').value,el('method').value,el('seed').value]
const num=()=>Math.min(2047,Math.max(0,Math.round(+el('num').value||1)-1))
const get=(i,t,j,m,s)=>parseInt(d.runs[s+m][j][2*i+t],16)
const fmt=v=>v.toFixed(5)
function render(){
const [t,j,m,s]=state(), i=num(),pre=m==='prestandard'
el('num').value=i+1
const key=tn[t]+prices[j],pick=d.summary[key+m]
el('tiles').innerHTML=['总损失','选错损失','额外时间'].map((a,k)=>'<div class="tile">'+a+'<b>'+(k===2?pick[k].toFixed(1)+' ms':fmt(pick[k]))+'</b></div>').join('')
let nums=[0,0,0,0,0],col=['#50717a','#cb7f49','#207c6b','#5aa6ac','#8a79ae'],names=['停止','原样重复','复现对方','单件标准','双件标准']
if(pre)names[0]='起初统一'
for(let seed of ['83','149','271'])for(let p=0;p<2048;p++)nums[pre?0:[0,1,1,2,2,3,3,4][get(p,t,j,m,seed)%8]]++
el('bar').innerHTML=nums.map((n,l)=>'<div style="width:'+n/61.44+'%;background:'+col[l]+'"></div>').join('')
el('legend').innerHTML=nums.map((n,l)=>'<span style="--c:'+col[l]+'">'+names[l]+' '+(n/61.44).toFixed(1)+'%</span>').join('')
el('compare').innerHTML=Object.keys(d.names).map(k=>'<tr class="'+(m===k?'pick':'')+'"><td>'+d.names[k]+'</td>'+d.summary[key+k].map((v,n)=>'<td>'+(n===2?v.toFixed(1):fmt(v))+'</td>').join('')+'</tr>').join('')
el('commands').textContent=pre?'第一轮起就用统一指令，左右最大横向指令均为 3.4 mm。':'首次接触的最大横向指令　左 '+d.amp[i][0].toFixed(3)+' mm　右 '+d.amp[i][1].toFixed(3)+' mm'
el('detail').innerHTML=[0,1].map(u=>{const v=get(i,u,j,m,s);return '<tr class="'+(u===t?'pick':'')+'"><td>'+['横扫','双脉冲'][u]+'</td><td>'+(pre?'起初统一':labels[v%8])+'</td>'+d.truth[i].map(a=>'<td>'+a[u].toFixed(6)+'</td>').join('')+'<td>'+(v>=8?'<strong>正确</strong>':'<strong class="miss">选错</strong>')+'</td></tr>'}).join('')
el('swap').innerHTML=['原始记录','仅换噪声','换成其他物体的感官记录'].map((x,n)=>x+'　<strong>'+labels[d.noise[s][n][i][t]]+'</strong>').join('<br>')
}
for(const l of ['method','goal','price','num','seed'])el(l).onchange=render
for(const l of ['next','different','wrong'])el(l).onclick=()=>{const [t,j,m,s]=state()
 for(let p=1;p<2049;p++){const i=(num()+p)%2048
 if(l==='next'||l==='different'&&get(i,t,j,m,s)%8!==get(i,1-t,j,m,s)%8||l==='wrong'&&get(i,t,j,m,s)<8){el('num').value=i+1;render();return}}
 el('commands').textContent='当前方法在这组记录里没有符合这个条件的案例。'}
render()
</script></html>"""
with open('08c-interactive.html','x',encoding='utf8')as f:
    f.write(page.replace('__DATA__',json.dumps(D,separators=(',',':'),ensure_ascii=False)))
print('viewer',len(D['runs']))
