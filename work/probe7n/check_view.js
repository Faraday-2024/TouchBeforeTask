// Offline UI logic checks only. No DOM or network access required.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const h=fs.readFileSync('../../outputs/07n-interactive.html','utf-8');
const code=h.match(/<script>([\s\S]*)<\/script>/)[1];
const doc={};
for(const [,id]of h.matchAll(/id="([^"]+)"/g))doc[id]={value:'',innerHTML:'',textContent:'',hidden:false};
for(const [id,v]of Object.entries({world:'early',metric:'1',at:'2',h:'8',test:'main',weight:'50',stress:'shift'}))doc[id].value=v;
vm.runInNewContext(code,{document:{getElementById:k=>doc[k]}},{timeout:1000});
const choose=(id,value)=>{doc[id].value=String(value);doc[id].oninput()};
function clean(id){assert(!/undefined|NaN|Infinity/.test(doc[id].innerHTML+doc[id].textContent))}
let n=0;
for(const w of ['early','late','center','split'])for(const m of [1,2])for(let j=1;j<=12;j++){
 choose('world',w);choose('metric',m);choose('at',j);
 assert.equal(doc.plot.innerHTML.match(/<circle/g).length,m==1?36:24);
 clean('plot');clean('reading');n++;
 if(w=='early'&&j==2&&m==2){assert(doc.reading.innerHTML.includes('0.0%'));assert(doc.reading.innerHTML.includes('86.6%'))}
}
for(const h of [8,96])for(const x of ['main','new','later','sooner']){
 choose('h',h);choose('test',x);
 clean('sTable');clean('stopNote');n++;
 assert.equal(doc.sTable.innerHTML.match(/<tr/g).length,x=='main'?6:5);
 if(h==8&&x=='main')assert(doc.sTable.innerHTML.includes('0.025368'))
}
for(const x of ['shift','brief','constant'])for(let p=0;p<=100;p+=5){
 choose('stress',x);choose('weight',p);
 clean('mix');clean('verdict');n++;
 assert.equal(doc.mix.innerHTML.match(/<tr/g).length,6)
}
doc.reset.onclick();assert.equal(doc.stress.value,'shift');assert.equal(doc.weight.value,50);
console.log('verified '+n+' interface combinations and reset');
