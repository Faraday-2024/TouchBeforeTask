const fs=require('fs'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync('../../outputs/07h-interactive.html','utf8');
const nodes=new Map(),buttons=[];
for(const [,id] of page.matchAll(/ id="([^"]+)"/g)){
  assert(!nodes.has(id));nodes.set(id,{style:{},value:id==='r'?50:0,addEventListener(k,f){this[k]=f}})
}
for(const [,x] of page.matchAll(/data-x="([^"]+)"/g))buttons.push({dataset:{x},addEventListener(k,f){this[k]=f}});
const document={getElementById:id=>nodes.get(id),querySelectorAll:s=>buttons};
const code=page.match(/<script>([\s\S]+)<\/script>/)[1];
const env=vm.createContext({document});
vm.runInContext(code,env);
for(let i=0;i<buttons.length;i++){
 buttons[i].click();console.log(i,nodes.get('best').textContent);
}
for(let i=0;i<=100;i++)for(let j=0;j<=100;j++){
 const v=env.compute(i/100,j/100);
 assert(Math.abs(v.mix.reduce((a,b)=>a+b,0)-1)<1e-10);
 assert(Math.max(...v.gain.map(Math.abs))<=.8);
 assert(v.gain[v.best]>=0);
}
assert.equal(env.compute(0,0).best,0);assert.equal(env.compute(1,0).best,3);
assert.equal(env.compute(0,1).best,2);assert.equal(nodes.get('cross').textContent,'23.9%');
console.log('5 presets, 10201 slider pairs verified without a browser');
