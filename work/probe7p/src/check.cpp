#include "task.hpp"
using namespace watch;
int firstBuy(const Policy& p,double a=tau){
 Belief b;
 for(int i=1;i<=8192;i++){
  if(p.read(b))return i;
  b.drift(a);
 }
 return -1;
}
int main(){
 auto menu=output("menu","n,h,price,alpha,first,margin256,margin512,marginInf");
 auto log=[&](Surface& surf){
  auto &p=surf.solution;
  auto test=[&](int n){Belief b;for(int i=0;i<n;i++)b.drift(surf.alpha);return p.margin(b);};
  menu<<surf.n<<','<<surf.steps<<','<<surf.cy<<','<<surf.alpha<<','<<firstBuy(p,surf.alpha)<<','<<test(256)<<','<<test(512)<<','<<p.margin({surf.alpha/(surf.alpha+tau),0})<<'\n';
 };
 for(double price:{.0025,.005,.01,.015,.02,.03,.04,.08}){
  Surface surf(96,tau,tau,price,price);
  for(int h:{1,2,4,8,16,32,48,64,96,128,192,256}){surf.until(h);log(surf);}
 }
 {Surface flat(96,0.);flat.until(96);log(flat);}
 vector<Policy> plans;
 for(int n:{48,96,192,288}){
  Surface surf(n);surf.until(96);if(n!=96)log(surf);
  plans.push_back(surf.solution);
 }
 auto &p=plans[1];
 auto data=output("check",header);
 for(int w=0;w<4;w++)for(int i=0;i<512;i++){
  Tape t(1820101,i,w);Diary self,donor;
  mt19937_64 rng(1823101000000ULL+i+w*50000ULL);
  auto save=[&](string label,const Score& score){
   data<<i<<','<<worlds[w]<<','<<label;score.row(data);
  };
  for(auto& plan:plans)save(plan.n==96?"planner":"grid"+to_string(plan.n),simulate(t,{"",'d'},plan,plan.n==96?&self:nullptr));
  save("threshold",simulate(t,{"",'g',1,1,.30,.3,.85},p));
  simulate(Tape(1822101,i,w),{"",'d'},p,&donor);
  save("foreign",simulate(t,{"",'x'},p,nullptr,&donor));
  auto mix=self;
  shuffle(mix.begin(),mix.end(),rng);
  save("full",simulate(t,{"",'x'},p,nullptr,&mix));
  mix=self;
  for(int j=0;j<N;j+=128)shuffle(mix.begin()+j,mix.begin()+j+128,rng);
  save("local",simulate(t,{"",'x'},p,nullptr,&mix));
  mix=self;
  for(int j=0;j<N;j+=128){
   array<vector<int>,9> slots;
   for(int k=j;k<j+128;k++)if(self[k].read)slots[t.t[k].y].push_back(k);
   for(auto ids:slots){
    auto perm=ids;shuffle(perm.begin(),perm.end(),rng);
    for(size_t k=0;k<ids.size();k++)mix[ids[k]].pair=self[perm[k]].pair;
   }
  }
  save("lateOnly",simulate(t,{"",'x'},p,nullptr,&mix));
 }
 cout<<"check complete "<<setprecision(14)<<benefit<<endl;
}
