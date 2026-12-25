#include "task.hpp"
using namespace watch;
int main(){
 auto val=output("validation","policy,gap,batch,entry,strength,uncertainty,loss");
 auto raw=output("main",header);
 auto tr=output("trace","episode,g,d,margin,read,check,y,z,act,state");
 auto atlas=output("grid","n,h,i,j,value,first,y,late");
 Surface surface(96);
 for(int h:{1,2,8,32,96}){
  surface.until(h);
  for(int i=0;i<=96;i+=8)for(int j=0;j<=i;j+=8)for(int y=0;y<=8;y++){
   int k=node(i,j);
   atlas<<96<<','<<h<<','<<i<<','<<j<<','<<surface.v[k]<<','<<surface.solution.early[k]<<','<<y<<','<<surface.solution.late[k][y]<<'\n';
  }
 }
 auto& dp=surface.solution;
 vector<Rule> candidates;
 for(double signal:{.3,.55,.75})for(double unc:{.60,.85}){
  for(double g:{.025,.05,.075,.10,.15,.20,.25,.30,.40,.50,.60}){
   candidates.push_back({"threshold",'g',1,1,g,signal,unc});
  }
  for(int k:{4,8,16,24,32,48,64,96,128,192}){
   candidates.push_back({"period",'p',k,1,0.,signal,unc});
   candidates.push_back({"random",'r',k,1,0.,signal,unc});
   for(int len:{2,4,8,16})if(len*2<=k)candidates.push_back({"burst",'b',k,len,0.,signal,unc});
  }
 }
 vector<Rule> plans={{"planner",'d'},{"myopic",'o'},{"blind",'n'},{"always",'a'},{"front",'e'},{"bands",'s'}};
 vector<Tape> tapes;tapes.reserve(384);
 for(int w=0;w<4;w++)for(int i=0;i<96;i++)tapes.emplace_back(1810101,i,w);
 map<string,pair<double,Rule>> best;
 for(auto &r:candidates){
  double z=0.;
  for(auto &t:tapes)z+=simulate(t,r,dp).loss/(N*tapes.size());
  val<<r.name<<','<<r.gap<<','<<r.len<<','<<r.g<<','<<r.clear<<','<<r.unc<<','<<z<<'\n';
  if(!best.count(r.name)||best[r.name].first>z)best[r.name]={z,r};
 }
 for(auto &item:best){
  auto r=item.second.second;plans.push_back(r);
  cout<<r.name<<" "<<r.gap<<" "<<r.len<<" "<<r.g<<" "<<r.clear<<" "<<r.unc<<" "<<item.second.first<<endl;
 }
 for(int w=0;w<int(worlds.size());w++){
  for(int i=0;i<512;i++){
   Tape t(1816101,i,w);
   for(auto &p:plans){
    Score sc=simulate(t,p,dp,nullptr,nullptr,(w==1&&i==0&&p.which=='d')?&tr:nullptr);
    raw<<i<<','<<worlds[w]<<','<<p.name;sc.row(raw);
   }
  }
  cout<<worlds[w]<<" complete"<<endl;
 }
 return 0;
}
