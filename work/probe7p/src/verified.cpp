#include "verified.hpp"
#include <sstream>
using namespace audit;
int main(){
 auto tab=output("nine","rep,h,j,meter,n,full,old,a0,a1,a2,a3,b0,b1,b2,b3,gain");
 mt19937_64 g(1853101);
 for(int i=0;i<40;i++){
  Hyp m;
  for(int t=0;t<i%29;t++){
   m.advance();
   for(int b=0;b<7;b++)m.see(int(unit(g)*J),int(unit(g)*2),factor(int(9*unit(g)),int(9*unit(g))));
  }
  int h=blocks-i%29;
  for(int j=0;j<J;j++)for(int meter=0;meter<2;meter++)for(int n=1;n<=span;n*=2)for(int full=0;full<=(n==1);full++){
   tab<<i<<','<<h<<','<<j<<','<<meter<<','<<n<<','<<full<<','<<m.old;
   for(auto& r:m.after)for(double v:r)tab<<','<<v;
   tab<<','<<offer(m,h,j,meter,n,full)<<'\n';
  }
 }
 auto tr=output("verified_trace","world,block,cut,newSlot,stuck,priorOld,query,meter,n,gain,endOld,favorite,newTop,cost");
 Scheme best={"fixed",'f',1,16,1,1};
 vector<Scheme> models={{"choose",'v'},{"normal",'o'},{"anchor",'a'},{"one",'p'},{"old",'l'},{"blind",'n'},best};
 for(int fresh:{0,1}){
  auto raw=output(fresh?"verified":"repaired",headline);
  for(int w=0;w<int(scenes.size());w++){
   for(int i=0;i<(fresh?512:256);i++){
    Series x(fresh?1856101:1846101,i,w);
    for(auto &p:models){
     bool show=fresh&&p.family=='v'&&i==0;
     ostringstream t;t<<setprecision(15);
     auto r=test(x,p,show?&t:nullptr);
     raw<<i<<','<<scenes[w]<<','<<p.name;r.save(raw);
     if(show){
      istringstream ss(t.str());string line;
      while(getline(ss,line))tr<<scenes[w]<<','<<line<<'\n';
     }
    }
   }
   cout<<fresh<<" "<<scenes[w]<<" done"<<endl;
  }
 }
}
