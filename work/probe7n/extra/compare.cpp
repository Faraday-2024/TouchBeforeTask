// compile.py prepends the unchanged definitions in src/reopen.cpp.
int main(){
 auto raw=output("control","rep,world,policy,checks,stopped,reopen,access,wrong,miss,alarm,train,deploy,total");
 for(int i=0;i<384;i++)for(int w=0;w<7;w++){
  Trial t(1681101,i,w);
  for(string label:{"decay","all_decay","freeze","all_flat","original"}){
   double p=(label=="all_flat"||label=="original")?1.:.92;
   string method=(label=="all_flat"||label=="all_decay")?"always":label;
   auto r=run(t,method,p,1);
   raw<<i<<','<<reg[w]<<','<<label<<','<<r.n<<','<<r.skip<<','<<r.reopen<<','<<r.access<<','<<r.wrong
      <<','<<r.miss<<','<<r.alarm<<','<<r.train<<','<<r.deploy<<','<<r.all()<<'\n';
  }
  if(i%64==63&&w==6)cout<<i+1<<" complete"<<endl;
 }
 return 0;
}
