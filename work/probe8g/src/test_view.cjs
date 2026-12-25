const fs=require('fs'),vm=require('vm'),assert=require('assert');
const doc=fs.readFileSync(process.argv[2],'utf8'),nodes={};
for(const m of doc.matchAll(/id="([^"]+)"/g))nodes[m[1]]={value:'',addEventListener(k,f){this[k]=f}};
nodes.task.value='last3';nodes.price.value='0.05';nodes.against.value='swapped';
const ctx=vm.createContext({document:{getElementById:k=>nodes[k]}});
vm.runInContext(doc.split('<script>')[1].split('</script>')[0],ctx);
assert(nodes.tiles.innerHTML.includes('10 / 10'));
let n=0;
for(const t of ['first3','last3'])for(const p of ['0','0.02','0.05','0.1','0.2'])for(const m of ['swapped','cell','cross_break','energy','pose_energy','pose','rank','blank']){
 nodes.task.value=t;nodes.price.value=p;nodes.against.value=m;nodes.against.change();
 for(const [node,rx,size] of [['pairs',/class="row"/g,10],['motions',/class="row"/g,6],['active',/<tr>/g,2],['single',/<tr /g,12]]){
  assert.equal((nodes[node].innerHTML.match(rx)||[]).length,size);
  assert(!/NaN|undefined|Infinity/.test(nodes[node].innerHTML));
 }
 n++;
}
console.log('PASS',n,'render combinations');
