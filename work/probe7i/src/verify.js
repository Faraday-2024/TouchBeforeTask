const fs=require('fs'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync('../../outputs/07i-interactive.html','utf8');
const nodes=new Map(),buttons=[];
for(const [,id] of page.matchAll(/ id="([^"]+)"/g)){
  assert(!nodes.has(id));nodes.set(id,{style:{},value:id[0]==='w'?25:0,addEventListener(k,f){this[k]=f}})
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
 const v=env.compute([i,100-i,j,100-j]);
 assert(Math.abs(v.mix.reduce((a,b)=>a+b,0)-1)<1e-10);
 assert(Math.max(...v.gain.map(Math.abs))<=.3);
 assert(v.gain[v.best]>=0);
}
assert.equal(buttons.length,4);
assert.equal(env.compute([0,0,0,0]).best,1);
assert.equal(env.compute([70,10,10,10]).best,0);
assert.equal(env.compute([0,0,1,0]).best,1);
assert.equal(env.compute([0,0,0,1]).best,0);
for(let i=0;i<4;i++)nodes.get('w'+i).value=0;
nodes.get('w0').input();
assert.equal(nodes.get('o0').textContent,'25.0%');
console.log('4 presets, zero weights, 10201 weight combinations verified without a browser');
for (let [m,x] of [['gain','+0.209'],['gain_keep','+0.146'],['equal_fee','+0.289']]){
 nodes.get('mode').value=m; nodes.get('mode').change();
 assert.equal(nodes.get('v3').textContent,x);
 assert(Number.parseFloat(nodes.get('v0').textContent)<0);
}
console.log('All 3 duration contrasts checked');
