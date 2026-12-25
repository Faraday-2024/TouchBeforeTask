const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const text=fs.readFileSync('../../outputs/07p-interactive.html','utf8');
const script=text.match(/<script>([\s\S]+)<\/script>/)[1];
assert(!/<(?:script|img|iframe|link)\b[^>]+(?:src|href)\s*=/i.test(text));
const el={};
for(const [,id] of text.matchAll(/id="([^"]+)"/g)){
 assert(!el[id]);el[id]={value:'',innerHTML:'',textContent:''};
}
el.world.value='mixed';el.t.value='159';
const ctx={document:{getElementById:id=>el[id]}};
vm.runInNewContext(script,ctx,{timeout:3000});
const set=(id,v)=>{el[id].value=String(v);el[id].oninput()};
let n=0;
const test=(...ids)=>{for(let id of ids)assert(el[id].innerHTML&&!/NaN|undefined|Infinity/.test(el[id].innerHTML),id);n++};
assert(el.decision.innerHTML.includes('157'));
assert(el.compare.innerHTML.includes('简单门槛更省'));
assert(el.bound.innerHTML.includes('0.908795'));
assert(el.source.innerHTML.includes('独立标尺 × 64'));
for(let h of [1,2,4,8,16,32,48,64,96,128,192,256])for(let c of [.0025,.005,.01,.015,.02,.03,.04,.08]){
 set('h',h);set('fee',c);test('decision');
 if(h===1||c>=.04)assert(el.decision.innerHTML.includes('未买'))
}
el.reset.onclick();assert(el.decision.innerHTML.includes('157'));
for(let i=1;i<=1024;i++){
 set('t',i);test('record','strip');assert(el.strip.innerHTML.includes(' now">'+i+'<'))
}
for(let a=0;a<9;a++)for(let b=0;b<9;b++)for(let c=0;c<9;c++)for(let d=0;d<9;d++){
 set('y1',a);set('z1',b);set('y2',c);set('z2',d);
 test('pair','evidence');assert(el.pair.innerHTML.includes('50.00%'));
 assert.equal(el.evidence.innerHTML.includes('同一方向'),((a<4)===(b<4))===((c<4)===(d<4)))
}
for(const gap of [1,2,8,32,128,512,1024]){set('lag',gap);test('pair','evidence')}
for(let k of [1,2,4])for(let p of [0,.25,.5,.75,1])for(let h of [64,128,256,512,1024,2048,4096]){
 set('k',k);set('dead',p);set('h2',h);test('gain','bound');assert.equal(el.gain.innerHTML.split('barRow').length,8);
 if(p==1)assert(el.bound.innerHTML.includes('不足以回本'))
}
for(let i=1;i<=32;i++)for(let p of [0,.05,.1,.25,.5,.75,1])for(let c of [.01,.0125,.015,.02,.025,.03,.04,.05,.06,.08]){
 set('block',i);set('risk',p);set('price',c);test('source');
 if(i===1)assert(el.source.innerHTML.includes('暂时不查'))
}
for(let w of ['mixed','stable','lag','both','late']){
 set('world',w);test('compare','results');assert.equal(el.results.innerHTML.split('<tr>').length,6)
}
console.log('offline interactions',n,'plus reset passed')
