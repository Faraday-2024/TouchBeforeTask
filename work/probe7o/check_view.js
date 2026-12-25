const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const page=fs.readFileSync('../../outputs/07o-interactive.html','utf8');
const script=page.match(/<script>([\s\S]+)<\/script>/)[1];
const el={},buttons=[];
for(const [,id] of page.matchAll(/id="([^"]+)"/g))el[id]={value:'',innerHTML:'',textContent:''};
for(const [k,v]of Object.entries({y:1,time:513,world:'main',fee:1.28,scene:'main',h:4096}))el[k].value=String(v);
el.keys.appendChild=b=>buttons.push(b);
const ctx={document:{getElementById:id=>el[id],createElement:()=>({setAttribute(k,v){this[k]=v}})}};
vm.runInNewContext(script,ctx,{timeout:2000});
const set=(k,v)=>{el[k].value=String(v);el[k].oninput()};
const check=id=>assert(!/NaN|undefined|Infinity/.test(el[id].innerHTML+el[id].textContent));
let n=0;
for(let mask=0;mask<64;mask++){
 let count=0;
 for(let j=0;j<6;j++){
  let bit=(mask>>j)&1;if(bit)count++;
  if((buttons[j]['aria-pressed']=='true')!==!!bit)buttons[j].onclick();
 }
 assert.equal(el.which.textContent.startsWith('仍'),count%2==0);
 for(let y=0;y<9;y++){
  set('y',y);check('bars');n++;
  let values=Array.from(el.bars.innerHTML.matchAll(/<b>([^<]+)<\/b>/g),m=>m[1]);
  assert.equal(values.length,2);assert.equal(values[0]==values[1],count%2==0)
 }
}
el.back.onclick();
for(const j of [1,2,128,512,513,514,1024]){set('time',j);check('readout');check('trace');n++}
for(const w of ['stable','slow','medium','fast','main'])for(const p of [0,.25,1,1.15,1.21,1.28,2,3]){
 set('world',w);set('fee',p);check('prices');check('diff');n++
}
el.restore.onclick();assert(el.prices.innerHTML.includes('0.068531'));
for(const w of ['main','real','fake','shared','weak','stable'])for(const h of [128,4096]){
 set('scene',w);set('h',h);check('ref');check('why');n++
}
console.log(n+' interactive combinations passed, plus resets');
