#include "ref.hpp"
int main(){
 auto val=output("ref_val","horizon,n,cost,best");
 auto raw=output("reference","rep,world,policy,horizon,loss,action,ordinary,fee,postCost,old,oracle,checks,accept,wrong,miss,share,setting,rate,change,model,eligible");
 auto grid=output("ref_grid","rep,world,horizon,expected,precise,certified,preciseSafe,changed,changedSafe");
 for(int h:{128,4096}){
  array<double,LIMIT+1> vet{};
  for(int i=0;i<48;i++)for(int type=1;type<=3;type++){
   Real env(1750101,i,type);Proposal p=propose(1750101,i,env);
   for(int fake=0;fake<2;fake++){
    auto game=Payoff(env,p,fake);
    auto s=Sequence(1750101,i,p,fake?oldRate:env.flip(p.setting,true));
    for(int n=0;n<=LIMIT;n++){
     bool yes=s.ratio[n]*p.reportedGain>p.harm+1.e-14;
     vet[n]+=loss(game,{p.share?n:0,yes},h)/(48*6);
    }
   }
  }
  int k=int(min_element(vet.begin(),vet.end())-vet.begin());
  for(int n=0;n<=LIMIT;n++)val<<h<<','<<n<<','<<vet[n]<<','<<(k==n)<<'\n';
  cout<<"horizon "<<h<<" fixed n "<<k<<endl;
  for(int i=0;i<256;i++){
   for(int type:{0,1,2,3,5}){
    Real env(1755101,i,type);Proposal p=propose(1755101,i,env);
    Table dp(p,h);
    for(int fake=0;fake<(type==3?3:(type==0||type==5?1:2));fake++){
     int w=type==0?6:(type==5?7:(fake==2?8:2*(type-1)+fake));
     auto game=Payoff(env,p,fake!=0);
     auto s=Sequence(1755101,i,p,fake==1?oldRate:env.flip(p.setting,true));
     auto a=dp.action(s),b=dp.action(s,true);
     if(i<6){
      Table dense(p,h,2000);
      auto a1=dense.action(s),b1=dense.action(s,true);
      grid<<i<<','<<refWorld[w]<<','<<h<<','<<dp.expect<<','<<dense.expect<<','<<dp.expectSafe<<','<<dense.expectSafe
       <<','<<(a.n!=a1.n||a.accept!=a1.accept)<<','<<(b.n!=b1.n||b.accept!=b1.accept)<<'\n';
     }
     auto emit=[&](string policy,Decide d){
      double regular=p.ordinaryCost/(128.*h);
      double cost=loss(game,d,h)+fee/128;
      raw<<i<<','<<refWorld[w]<<','<<policy<<','<<h<<','<<cost+regular<<','<<(d.accept?game.newAction:game.old)
        <<','<<regular<<','<<refFee*d.n/(128.*h)<<','<<cost<<','<<game.old+fee/128<<','<<game.oracle+fee/128
        <<','<<d.n<<','<<d.accept<<','<<(d.accept&&game.newAction>game.old+1.e-10)
        <<','<<(!d.accept&&game.newAction<game.old-1.e-10)<<','<<p.share<<','<<p.setting<<','<<p.f[p.setting]
        <<','<<game.old-game.newAction<<','<<p.modeled<<','<<(p.share>0)<<'\n';
     };
     emit("plan",a);emit("guard",b);emit("ratio",dp.threshold(s));
     int m=p.share?k:0;emit("fixed",{m,dp.choose(s,m)});
     emit("adopt",{0,p.share>0});emit("keep",{0,false});emit("now",{0,dp.choose(s,0)});
    }
   }
   if(i%64==63)cout<<"complete "<<i+1<<endl;
  }
 }
 return 0;
}
