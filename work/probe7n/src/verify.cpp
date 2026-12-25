#include "lattice.hpp"
int main(){
 auto lat=output("latcheck","history,t,s,mu,product,now,later,var");
 auto dp=output("dpcheck","history,t,p,check,value");
 auto fit=output("emcheck","step,t,support");
 Lattice l;Memory m;
 for(int k=0;k<=36;k++){
  if(k){
   int t=k<=12?9:(k*5)%T;
   int y=(k*7+2)%9;
   l.record(t,y);
   Path seen;seen.fill(-1);seen[t]=y;
   if(k>12)seen[(t+1)%T]=(y+1)%9;
   m.learn(seen);
  }
  for(int j=0;j<K;j++)fit<<k<<','<<j<<','<<m.v[j]<<'\n';
  if(k!=0&&k!=12&&k!=24&&k!=36)continue;
  auto a=l.calc(true);auto q=pick(a,.08,8,true);
  DP solver;solver.solve(hazards(m.v),.08);
  for(int t=0;t<T;t++){
   for(int j=0;j<T;j++)lat<<k<<','<<t<<','<<j<<','<<a.f[t]<<','<<a.joint[t][j]
       <<','<<q.now[t]<<','<<q.later[t]<<','<<q.variance[t]<<'\n';
   for(int j=0;j<=L;j++)dp<<k<<','<<t<<','<<double(j)/L<<','<<solver.ask[t][j]<<','<<solver.val<<'\n';
  }
 }
 cout<<"wrote independent validation targets"<<endl;
 return 0;
}
