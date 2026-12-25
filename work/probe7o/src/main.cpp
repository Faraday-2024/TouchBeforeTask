#include "forecast.hpp"
int main(){
 auto validation=output("validation","family,setting,loss");
 auto raw=output("main","rep,world,policy,cut,loss,train,deploy,checks,fee,wrong,miss,alarm,mse,held,chosen,w8,wfinal,wpeak,open8,seen8,lateMSE,when,chosenMSE,trigger");
 auto trace=output("trace","episode,stage,y,prior,after,pLong,pShort,pMix,p5,p9");
 double opt=0,mix=0;
 for(string f:{"discount","mix"}){
  double best=1.e6;
  vector<double> pars=f=="discount"?vector<double>{.75,.80,.85,.9,.92,.95,.97,1.}:vector<double>{.2,.4,.5,.6,.8};
  for(double a:pars){
   double val=0;Rule r=f=="discount"?Rule{"discount",a}:Rule{"mix",1.,a};
   for(int i=0;i<48;i++)for(int w=0;w<4;w++)val+=run(Trial(1710101,i,w),r).total()/(48*4);
   validation<<f<<','<<a<<','<<val<<'\n';
   if(val<best){if(f=="discount")opt=a;else mix=a;best=val;}
  }
  cout<<f<<" "<<best<<" picked "<<(f=="discount"?opt:mix)<<endl;
 }
 validation.flush();
 vector<Rule> rules={{"long",1.},{"short",.8},{"default",.92},{"blend",1.,mix},{"adapt",1.,.5,true},
  {"always",1.,.5,true,'a'},{"random",1.,.5,true,'u'},{"cycle",1.,.5,true,'c'},
  {"randomFixed",opt,0,false,'u'},{"randomBlend",1.,mix,false,'u'}};
 if(opt!=.8&&opt!=.92&&opt!=1.)rules.push_back({"fixed",opt});
 for(auto rule:rules){
  for(int i=0;i<192;i++)for(int w=0;w<9;w++){
   auto trial=Trial(1716101,i,w);auto res=run(trial,rule,(i==0&&w==3&&rule.tag=="adapt")?&trace:nullptr);
   raw<<i<<','<<names[w]<<','<<rule.tag<<','<<trial.cut+1;res.emit(raw);
  }
  cout<<"done "<<rule.tag<<endl;raw.flush();
 }
 return 0;
}
