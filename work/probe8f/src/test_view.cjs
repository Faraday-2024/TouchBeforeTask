const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(process.argv[2]||'results/08f.html','utf8'),c={};
for(const m of html.matchAll(/id="([^"]+)"/g))c[m[1]]={value:'',addEventListener(k,f){this[k]=f}};
c.sensor.value='wrench';c.task.value='first3';c.holdtask.value='first3';c.cost.value='5';
const document={getElementById:k=>c[k],querySelectorAll:()=>Object.values(c)};
const context=vm.createContext({document});vm.runInContext(html.split('<script>')[1].split('</script>')[0],context);
let n=0;
for(const key of vm.runInContext('Object.keys(M)',context)){
 [c.sensor.value,c.source.value,c.target.value]=key.split('|');c.source.change();
 assert.equal((c.rows.innerHTML.match(/class="row"/g)||[]).length,5);
 assert(!/NaN|undefined|Infinity/.test(c.rows.innerHTML));n++;
}
for(const key of vm.runInContext('Object.keys(P)',context)){
 [c.task.value,c.method.value,c.cost.value]=key.split('|');c.cost.change();
 assert.equal((c.values.innerHTML.match(/<tr>/g)||[]).length,5);
 assert(!/NaN|undefined|Infinity/.test(c.values.innerHTML));n++;
}
for(const task of ['first3','last3']){
 c.holdtask.value=task;c.holdtask.change();
 assert.equal((c.hold.innerHTML.match(/<tr>/g)||[]).length,14);
 assert(!/NaN|undefined|Infinity/.test(c.hold.innerHTML));n++;
}
console.log('PASS',n,'render settings');
