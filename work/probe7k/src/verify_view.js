const fs=require('fs'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync('../../outputs/07k-interactive.html','utf8');
const nodes=new Map(),buttons=[];
for(const [,id] of page.matchAll(/ id="([^"]+)"/g)){
  assert(!nodes.has(id));nodes.set(id,{style:{},value:id==='s0'?30:50,setAttribute(k,v){this[k]=v},addEventListener(k,f){this[k]=f}})
}
for(const [,x] of page.matchAll(/data-x="([^"]+)"/g))buttons.push({dataset:{x},setAttribute(k,v){this[k]=v},addEventListener(k,f){this[k]=f}});
const document={getElementById:id=>nodes.get(id),querySelectorAll:s=>buttons};
const code=page.match(/<script>([\s\S]+)<\/script>/)[1];
const env=vm.createContext({document});
vm.runInContext(code,env);


assert.equal(buttons.length,9);
for(let t=0;t<4;t++){
 buttons[t].click();
 for(let p=0;p<5;p++){
  buttons[p+4].click();
  assert.equal(buttons.filter(b=>b['aria-pressed']==='true').length,2);
  let total=0;
  for(let j=0;j<3;j++) total+=parseFloat(nodes.get('seg'+p+j).style.width);
  assert(Math.abs(total-100)<1e-10);
  const row=vm.runInContext('data['+t+']['+p+']',env);
  assert(row.upper>=row.context_accuracy);
  assert.equal(nodes.get('actual').textContent,(100*row.context_accuracy).toFixed(1)+'%');
 }
}
buttons[0].click();buttons[6].click();
assert.equal(nodes.get('cap').textContent,'61.7%');
assert.equal(nodes.get('actual').textContent,'50.6%');
console.log('20 chart selections, 256-pair totals and accuracy bounds checked without opening a browser');
