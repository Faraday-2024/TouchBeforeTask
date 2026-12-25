const fs=require('fs'),vm=require('vm'),assert=require('assert')
const s=fs.readFileSync('../../outputs/07l-interactive.html','utf8').split('<script>')[1].split('</script>')[0]
const slots={}
for(const n of ['rate','winner','facts','bars','detail','pct'])slots[n]={value:50,addEventListener:(key,cb)=>{slots.cb=cb}}
const scope={document:{getElementById:n=>slots[n]}}
vm.createContext(scope);vm.runInContext(s,scope)
assert.ok(slots.facts.innerHTML.includes("4 / 256")&&slots.facts.innerHTML.includes("253 / 256"))
for(let p=0;p<=100;p++){
 slots.rate.value=p;slots.cb()
 assert.equal(slots.pct.textContent,p+'%')
 assert.equal(slots.bars.innerHTML.split('class="row ').length-1,10)
 assert(!/NaN|undefined/.test(slots.bars.innerHTML))
 const rows=vm.runInContext('series('+p+'/100)',scope)
 for(let k=0;k<rows.length;k++){
  let x=rows[k];assert(x.loss<.4&&Math.abs(x.loss-x.fee-x.error)<1e-10)
  if(k)assert(rows[k-1].loss<=x.loss)
 }
}
console.log('All 101 slider values, ranks, receipts and labels verified offline.')

