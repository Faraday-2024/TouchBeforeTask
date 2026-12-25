#include "expand.hpp"
int main(){
 auto out=output("expand","rep,world,policy,loss,task,oracle,old,fee,mse,sign,ambiguous,checks,alarm,pre,first,locate,posterior,extended,margin,prior_mse");
 auto log=output("witness","rep,world,policy,index,x,y,z,mask,key,expLog,upper,gap");
 for(int i=0;i<256;i++){
  mt19937_64 gen(uint64_t(1740101)*1000003+i);
  vector<Stimulus> trials;for(int t=0;t<144;t++)trials.emplace_back(gen);
  for(int world=0;world<7;world++){
   Real env(1740101,i,world);
   Extended start;
   for(int t=0;t<128;t++){
    auto a=trials[t].pair(env);
    if(world==3){
     auto u=trials[t].pair(Real(1740101,i,4));auto q=trials[t].pair(Real(1740101,i,6));
     assert(a.x==u.x&&a.y==u.y&&a.z==u.z&&a.z==q.z);
    }
    start.see(a);
    if(i<2&&world==3)log<<i<<",xor3,common,"<<t+1<<','<<a.x<<','<<a.y<<','<<a.z<<','<<env.mask<<','<<env.key<<','<<start.logEvidence<<','<<(t==127?start.c.upper():0)<<','<<start.margin<<'\n';
   }
   if(world==3||world==4){
    int j=Real(1740101,i,7-world).ix;
    for(int k=0;k<3;k++)assert(start.w[3*j+k]==start.w[3*env.ix+k]);
   }
   auto prior=evaluate(env,start,start.hit!=0);
   for(auto pol:tactics){
    Extended m=start;int odd=0;
    for(int t=128;t<144;t++){
     int x=m.choose(pol,trials[t].design);odd+=bits(x)%2;
     auto a=trials[t].pair(env,x);m.see(a);
     if(i<2&&world==3)log<<i<<",xor3,"<<pol<<','<<t+1<<','<<a.x<<','<<a.y<<','<<a.z<<','<<env.mask<<','<<env.key<<','<<m.logEvidence<<','<<(m.n%4==0?m.c.upper():0)<<','<<m.margin<<'\n';
    }
    auto r=evaluate(env,m,m.use(pol));
    double bill=fee*(144*9+odd)/(128*4096.);
    bool use=m.use(pol);int target=env.ix;
    double post=0.;
    if(target>=0&&world!=6)for(int k=0;k<3;k++)post+=m.w[3*target+k];
    bool loc=target>=0&&world!=6&&use&&target==m.best();
    out<<i<<','<<cores[world]<<','<<pol<<','<<r.task+bill+fee/128.<<','<<r.task<<','<<r.oracle+fee/128.<<','<<r.old+fee/128.
     <<','<<bill<<','<<r.mse<<','<<r.sign<<','<<r.blind<<','<<odd<<','<<(m.hit!=0)<<','<<(start.hit!=0)<<','<<m.hit<<','<<loc<<','<<post
     <<','<<use<<','<<m.margin<<','<<prior.mse<<'\n';
   }
  }
  if(i%64==63)cout<<i+1<<" independent replications"<<endl;
 }
 return 0;
}
