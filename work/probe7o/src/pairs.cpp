#include "link.hpp"
int main(){
 auto raw=output("pairs","rep,world,policy,steps,loss,profit,task,fee,old,oracle,emp,brier,rate_mse,prob_mse,sign,alarm,locate,exact,hit,peak,nll,clarity,exposure,posterior");
 auto trace=output("pair_trace","e,x,y,z,forecast,likelihood,lr,weight");
 cout<<"E abs(signal) "<<catalog.baseLoss<<" E squared "<<catalog.power<<endl;
 for(int i=0;i<256;i++)for(int w=0;w<7;w++){
  Samples s(1731101,i,w,128);
  for(string policy:options){
   Learner agent;double clarity=0,exposed=0;
   for(int t=0;t<128;t++){
    int selected=agent.choose(s.rounds[t],policy,s.random[t]);
    const auto &x=s.rounds[t][selected];
    double p=agent.forecast(x.x).mean;
    if(i==0&&w==2&&policy=="disagree")trace<<t+1<<','<<x.x<<','<<x.y<<','<<x.z<<','<<p<<','<<probability(late(p,x.y),x.z);
    agent.record(x.x,x.y,x.z);
    if(i==0&&w==2&&policy=="disagree")trace<<','<<agent.logLR<<','<<agent.w[0]<<'\n';
    clarity+=abs(signal(x.y));exposed+=s.env.flip(x.x,true)>oldRate;
    int n=t+1;if(n!=32&&n!=64&&n!=128)continue;
    Eval v=assess(s,[&](int j){return agent.forecast(j).mean;});
    double bill=trainingFee(n*8,n);double total=v.task+bill+fee/H;
    bool exact=agent.identify()==s.env.target;
    bool alert=agent.hit>0;bool locate=alert&&exact;
    raw<<i<<','<<settings[w]<<','<<policy<<','<<n<<','<<total<<','<<v.old+fee/H-total
       <<','<<v.task<<','<<bill<<','<<v.old+fee/H<<','<<v.oracle+fee/H<<','<<v.emp<<','<<v.brier
       <<','<<v.mse<<','<<v.mse*catalog.power<<','<<v.match<<','<<alert<<','<<locate<<','<<exact
       <<','<<agent.hit<<','<<agent.peak<<','<<agent.nll/n<<','<<clarity/n<<','<<exposed/n<<','<<1-agent.w[0]<<'\n';
   }
  }
 }
 cout<<"finished paired experiment"<<endl;
 return 0;
}
