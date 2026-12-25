const fs=require("fs"),vm=require("vm"),assert=require("assert");
let d={},c={document:{getElementById:k=>d[k]??=( {value:k==='f'?1:k==='d'?.16:150} )}};
let js=fs.readFileSync('../../outputs/07m-interactive.html','utf8').split('<script>')[1].split('</script>')[0];
vm.createContext(c);vm.runInContext(js,c)
for(let f of [0,.25,1])for(let z of [.16,.32]){
 d.f.value=f;d.d.value=z;d.d.oninput();d.jump.onclick();
 const a=vm.runInContext("current()",c);
 assert.equal(d.time.value,Math.min(a.t,767));
 for(let v of [0,1,Math.min(a.t-1,767),Math.min(a.t,767),767]){
  d.time.value=v;d.time.oninput();
  assert.equal(d.stats.innerHTML.split('<tr').length-1,6)
  assert(!/NaN|undefined/.test(d.plot.innerHTML+d.stats.innerHTML+d.reading.textContent))
 }
}
console.log('Six settings, both sides of each threshold, table and jump verified offline.')
