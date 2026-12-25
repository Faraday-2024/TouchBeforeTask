const fs=require('fs'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync('../../outputs/07j-interactive.html','utf8');
const nodes=new Map(),buttons=[];
for(const [,id] of page.matchAll(/ id="([^"]+)"/g)){
  assert(!nodes.has(id));nodes.set(id,{style:{},value:id==='s0'?30:50,addEventListener(k,f){this[k]=f}})
}
for(const [,x] of page.matchAll(/data-x="([^"]+)"/g))buttons.push({dataset:{x},addEventListener(k,f){this[k]=f}});
const document={getElementById:id=>nodes.get(id),querySelectorAll:s=>buttons};
const code=page.match(/<script>([\s\S]+)<\/script>/)[1];
const env=vm.createContext({document});
vm.runInContext(code,env);

assert.equal(buttons.length,6);
for (const b of buttons)b.click();
for(let i=0;i<2;i++){
 for(let p=0;p<=100;p++){
   const slider=nodes.get('s'+i);
   slider.value=p;slider.input();
   assert.equal(nodes.get('w'+i).textContent,p+'%');
   let v=nodes.get('chart'+i).innerHTML;
   assert(v.includes('<polygon')&&v.includes('<circle')&&!v.includes('NaN'));
   let [a,l,h]=vm.runInContext('data['+i+']['+p+']',env);
   assert(l<=a&&a<=h&&l> -1.3&&h<1.25);
 }
}
assert.equal(nodes.get('avg0').textContent,'+0.575');
assert.equal(nodes.get('avg1').textContent,'+0.016');
console.log("202 interactive settings, six presets and plot bounds checked.");
for (const [p,a] of [[0,'-13.54'],[50,'+7.55'],[100,'+28.65']]){
 nodes.get('ratio').value=p;nodes.get('ratio').input();
 assert.equal(nodes.get('dir').textContent,a+' 个百分点');
}
for(let p=0;p<=100;p++) {
 nodes.get('ratio').value=p;nodes.get('ratio').input();
 assert(!nodes.get('money').textContent.includes('NaN'));
}
console.log('101 additional rate mixtures and all three reference marks checked.');
