const fs=require('fs'), vm=require('vm'),assert=require('assert');
const h=fs.readFileSync(process.argv[2]||'results/08e.html','utf8');
const controls={};
for(const hit of h.matchAll(/id="([^"]+)"/g)){controls[hit[1]]={id:hit[1],value:0,selectedIndex:0,addEventListener(k,f){this[k]=f}}}
const c=controls;
const src=h.split('<script>')[1].split('</script>')[0];
c.model.value='linear';c.rule.value='w';c.trial.value='5';
const context={document:{getElementById:k=>c[k],querySelectorAll:()=>Object.values(c)}};
vm.runInNewContext(src,context);
let n=0;
for(let i=0;i<5;i++)for(let a=0;a<2;a++)for(let b=0;b<2;b++)for(let m of ['linear','network']){
 c.obj.selectedIndex=i;c.motion.selectedIndex=a;c.source.selectedIndex=b;c.model.value=m;
 for(let r of ['w','one','four','full','none','manual']){
  c.rule.value=r;
  for(let j=5;j<=30;j++){
   c.trial.value=String(j);c.manual.value=String(j+30);
   (r==='manual'?c.manual:c.trial).input();
   assert(Number.isFinite(Number(c.ratio.textContent)));
   if(r==='none')assert.equal(c.ratio.textContent,'1.000');
   if(r==='full')assert.equal(c.ratio.textContent,c.unscaled.textContent);
   assert(!/NaN|undefined|Infinity/.test(c.plot.innerHTML));
   assert.equal((c.plot.innerHTML.match(/<circle /g)||[]).length,16);
   n++;
  }
 }
}
console.log('PASS',n,'render state checks');
