"""Offline viewer of frozen retrieval decisions. No external dependencies in the page."""
import numpy as np,csv,json,base64
from pathlib import Path
keys={'future':'预测三种动作','canonical':'预测标准幅度接触','vary':'预测随机幅度接触','exact':'原样重复接触','horizontal':'只预测带载横拖','vertical':'只预测按压与冲击','mixedup':'打乱后果对应','reconstruct':'重建原始记录','sensory':'只重建力和位置','pca8':'主成分压缩','summary8':'手写八项统计','rank':'按练习得分排序','feedback':'预测练习得分','random':'未训练网络','latent':'遮挡表征预测','raw':'完整原始序列','commands':'只用控制指令','shuffle':'打乱练习得分'}
old=np.load('data/experience.npz')['x'][:2560]
new=np.load('data/new_x.npy').reshape(-1,160,6)
v=np.concatenate([old,new])[:,:,:2]
assert abs(v).max()<32
signal=base64.b64encode(np.rint(1000*v).astype('<i2').tobytes()).decode()
w=np.load('data/held.npz')['w'][:2560];q=np.load('data/new_held.npz')['w']
blind=np.abs(q[:,None,:]-w[None,:,:]).mean(1)
chosen=np.load('results/lookup.npz')
data=dict(names=keys,W=w.tolist(),Q=q.tolist(),sd=w.std(0).tolist(),B=blind.tolist(),idx={k:chosen[k].tolist()for k in chosen.files},summary={})
for row in csv.DictReader(open('results/retrieval.csv')):
    data['summary'][row['method']+str(int(row['condition']=='changed'))]=[float(row[t])for t in ['gain','slip','indent','rebound']]
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>一次触摸，找回哪段经验？ · 08A</title>
<style>
*{box-sizing:border-box}body{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;background:#f4f3ee;color:#1b3332;margin:0}main{max-width:1080px;margin:auto;padding:30px 4% 50px}h1{font-size:clamp(28px,4.5vw,46px);letter-spacing:-1px;margin:7px 0 8px}h2{font-size:20px;margin:0 0 10px}small,.muted{font-size:14px;color:#546663}.tag{letter-spacing:2px;font-size:13px;color:#20685c;font-weight:700}section{background:#fffffc;border:1px solid #dbdfd6;border-radius:15px;padding:22px;margin:18px 0}select,input,button{font:inherit;padding:7px 11px;border:1px solid #b5c6c2;border-radius:7px;color:#1b3332;background:#fff}button{cursor:pointer}button:hover,button:focus{background:#dcf1e9}.row{display:flex;gap:10px;align-items:end;flex-wrap:wrap}label{display:grid;font-size:14px;gap:4px}input{width:90px}p{margin:8px 0}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}.card{padding:12px;background:#edf4ee;border-radius:10px}.card b{display:block;font-size:26px;color:#006759;font-variant-numeric:tabular-nums}.teal{color:#007764}.rust{color:#b34d1d}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}td,th{padding:7px 8px;border-bottom:1px solid #e1e4db;text-align:right}td:first-child,th:first-child{text-align:left}.chart{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:10px 0}svg{width:100%;background:#f7f8f4;border-radius:8px;display:block}#verdict{font-weight:650} @media(max-width:680px){.cards{grid-template-columns:1fr 1fr}.chart{grid-template-columns:1fr}section{padding:14px}td,th{padding:6px 3px;font-size:13px}.card b{font-size:22px}}
</style>
<main><div class="tag">具身记忆　/　08A　·　MUJOCO 接触仿真</div>
<h1>一次触摸，找回哪段经验？</h1>
<p>从 2,560 条旧经验中找最接近的一条。选定以后，再比较两件物体在三个新动作下的结果。检索器看不到下表的结果。</p>
<section><div class="row"><label>记忆怎样学<select id="model"></select></label><label>接触幅度<select id="cond"><option value="1">超出训练范围</option><option value="0">训练范围内</option></select></label></div>
<div id="stats" class="cards"></div><small>上方是 768 个物体相对均匀随机检索的平均差距缩小比例。联合值在按任务标准差换算后合并。网络取 3 个种子的平均。负值表示检索更差。</small></section>
<section><h2>逐个核对仿真轨迹</h2><div class="row"><label>新物体编号<input type="number" id="num" min="1" max="768" value="1"></label><label>网络种子<select id="seed"><option>83</option><option>149</option><option>271</option></select></label><button id="prev">上一件</button><button id="next">下一件</button><button id="worst">看误差最大的一件</button><button id="median">看中位案例</button></div>
<p id="choice"></p><div id="chart" class="chart"></div><small>首次探测的两个执行器力通道，横轴为时间。显示精度 0.001 N。编号从 1 起。</small>
<table><thead><tr><th>新动作 · 毫米</th><th>新物体</th><th>旧经验</th><th>绝对差</th><th>随机均差</th></tr></thead><tbody id="values"></tbody></table><p id="verdict"></p>
<small>误差按三个任务的标准差换算。随机均差取当前新物体与全部旧物体的平均。单个案例的误差按当前种子计算。此处只检验检索，未训练下游读出，也未执行真机控制。</small></section>
<p class="muted">建议先在同一物体上切换“只预测按压与冲击”和“只预测带载横拖”，观察滑移列。再换到误差最大的案例看边界。下方按钮只切换样本，不会筛选上方的总体统计。</p></main>
<script>
const d=__DATA__, bytes=Uint8Array.from(atob('__SIGNAL__'),c=>c.charCodeAt(0)), raw=new DataView(bytes.buffer)
const el=id=>document.getElementById(id),fmt=x=>x.toFixed(3),pct=x=>(100*x).toFixed(1)+'%',names=['滑移','压入','回弹']
for(const [k,v]of Object.entries(d.names)) el('model').add(new Option(v,k))
function graph(a,b,ch){
 const line=i=>Array.from({length:160},(_,t)=>raw.getInt16((i*160+t)*4+2*ch,true)/1000)
 const u=line(a),v=line(b),hi=Math.max(...u,...v,0)+.04,lo=Math.min(...u,...v,0)-.04
 const y=x=>34+120*(hi-x)/(hi-lo),path=(arr,color)=>'<polyline stroke="'+color+'" fill="none" stroke-width="1.8" points="'+arr.map((x,i)=>(48+373*i/159)+','+y(x)).join(' ')+'"/>'
 return '<svg viewBox="0 0 434 184" role="img" aria-label="两条力轨迹"><g font-size="13" fill="#385855"><text x="48" y="20">'+(ch?'竖直':'水平')+'力 / N</text><text x="4" y="40">'+hi.toFixed(2)+'</text><text x="4" y="155">'+lo.toFixed(2)+'</text><text x="48" y="175">1</text><text x="372" y="175">160 ms</text></g><path stroke="#c5d7d2" d="M48 '+y(0)+'H421"/>'+path(v,'#c65b20')+path(u,'#007764')+'</svg>'
}
function draw(mode){
 const key=el('model').value,s=+el('cond').value,isnet=!!d.idx[key+'_83'];el('seed').disabled=!isnet
 const list=d.idx[key+'_'+(isnet?el('seed').value:0)], stats=d.summary[key+s]
 el('stats').innerHTML=stats.map((z,i)=>'<div class="card">'+['综合差距缩小','滑移','压入','回弹'][i]+'<b>'+pct(z)+'</b></div>').join('')
 const sum=a=>a.reduce((r,x,j)=>r+x/d.sd[j],0),err=i=>d.Q[i].map((x,j)=>Math.abs(x-d.W[list[i][s]][j]))
 let i=Math.min(767,Math.max(0,Math.round(+el('num').value||1)-1))
 if(mode==='worst'||mode==='median'){const order=list.map((_,j)=>[j,sum(err(j))]).sort((a,b)=>a[1]-b[1]);i=order[mode==='worst'?767:383][0]}
 el('num').value=i+1
 const z=list[i][s],gap=err(i),a=d.Q[i],b=d.W[z],ref=d.B[i]
 el('choice').innerHTML='<strong class="teal">新物体 #'+(i+1)+'</strong>　检索到　<strong class="rust">旧经验 #'+(z+1)+'</strong>'
 el('chart').innerHTML=graph(2560+2*i+s,z,0)+graph(2560+2*i+s,z,1)
 el('values').innerHTML=names.map((t,j)=>'<tr><td>'+t+'</td>'+[a,b,gap,ref].map(arr=>'<td>'+fmt(arr[j])+'</td>').join('')+'</tr>').join('')
 const h=1-sum(gap)/sum(ref);el('verdict').textContent='这一件的综合差距比随机检索'+(h>=0?'缩小':'增加')+pct(Math.abs(h))
}
for(const id of ['model','cond','num','seed'])el(id).onchange=()=>draw()
el('prev').onclick=()=>{el('num').value=(+el('num').value+766)%768+1;draw()}
el('next').onclick=()=>{el('num').value=(+el('num').value)%768+1;draw()}
for(const id of ['worst','median'])el(id).onclick=()=>draw(id)
draw()
</script></html>"""
page=page.replace('__DATA__',json.dumps(data,separators=(',',':'),ensure_ascii=False)).replace('__SIGNAL__',signal)
with open('08a-interactive.html','x',encoding='utf8')as f:f.write(page)
print('offline HTML',len(page))
