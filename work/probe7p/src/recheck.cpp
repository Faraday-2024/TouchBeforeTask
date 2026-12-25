#include "recheck.hpp"
#include <sstream>
using namespace audit;
int main(){
 auto val=output("meter_validation","gap,n,instrument,target,loss");
 auto raw=output("meter",headline);
 auto tr=output("meter_trace","world,block,cut,newSlot,stuck,priorOld,query,meter,n,gain,endOld,favorite,newTop,cost");
 vector<Series> examples;examples.reserve(64);
 for(int i=0;i<64;i++)examples.emplace_back(1840101,i,0);
 Scheme best;double minimum=1;
 for(int g:{1,2,3,4,6,8})for(int n:{2,4,8,16,32,64})for(int k:{0,1,2})for(int goal:{0,1}){
  Scheme a={"fixed",'f',g,n,k,goal};double z=0;
  for(auto &x:examples)z+=test(x,a).loss/(steps*64);
  if(z<minimum){minimum=z;best=a;}
  val<<g<<','<<n<<','<<k<<','<<goal<<','<<z<<'\n';
 }
 cout<<"best every "<<best.gap<<" blocks, n "<<best.n<<" instrument "<<best.meter<<" target "<<best.target<<" loss "<<minimum<<endl;
 vector<Scheme> models={{"choose",'v'},{"normal",'o'},{"anchor",'a'},{"one",'p'},{"old",'l'},{"blind",'n'},best};
 for(int w=0;w<int(scenes.size());w++){
  for(int i=0;i<256;i++){
   Series x(1846101,i,w);
   for(auto &p:models){
    bool show=p.family=='v'&&i==0;
    ostringstream t;t<<setprecision(15);
    auto r=test(x,p,show?&t:nullptr);
    raw<<i<<','<<scenes[w]<<','<<p.name;r.save(raw);
    if(show){
     istringstream ss(t.str());string line;
     while(getline(ss,line))tr<<scenes[w]<<','<<line<<'\n';
    }
   }
  }
  cout<<scenes[w]<<" done"<<endl;
 }
}
