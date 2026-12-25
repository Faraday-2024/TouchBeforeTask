#include "live.hpp"
struct Outcome{
 double task=0,reads=0,error=0,speed=0;
 double cost()const{return task+reads*costs+costs;}
};
vector<Solve> highres;
Outcome evaluate(const Tape& t,int plan,const array<double,3>& cut){
 HMM f(-1);Outcome a;
 for(auto &e:t.events){
  double p=f.mean;int bin=(f.speed>=.02)+(f.speed>=.08);
  bool ask;
  if(plan==0||plan==1)ask=(plan==0?policy:highres)[nearSpeed(f.speed)].check(p,e.y);
  else ask=abs(signal(e.y))*sqrt(sqrt(max(0.,4*p*(1.-p))))>=cut[bin];
  bool act=signal(e.y)*(1-2*p)>0;
  a.task+=.16*(act!=e.safeLater)/E;a.reads+=double(ask)/E;a.error+=double((p>.5)!=e.dangerB)/E;a.speed+=f.speed/E;
  f.update(ask?e.stamp:0.);
 }
 return a;
}
int main(){
 for(auto h:hs){policy.emplace_back(h);highres.emplace_back(h,1600);}
 auto val=output("fine_val","low,mid,high,loss");
 auto out=output("fine","rep,world,policy,loss,task,check,error,speed");
 vector<Tape> held;held.reserve(384);
 for(int i=0;i<96;i++)for(int w=0;w<4;w++)held.emplace_back(1786101,i,w);
 double best=1.;array<double,3> fit{};const array<double,5> values={.35,.45,.55,.65,.75};
 for(double x:values)for(double y:values)for(double z:values){
  array<double,3> cut={x,y,z};double m=0;
  for(auto& t:held)m+=evaluate(t,2,cut).cost()/held.size();
  val<<x<<','<<y<<','<<z<<','<<m<<'\n';
  if(m<best){best=m;fit=cut;}
 }
 cout<<"chosen "<<fit[0]<<" "<<fit[1]<<" "<<fit[2]<<" "<<best<<endl;
 array<string,4> tag={"coarse","fine","strata","threshold"};
 for(int i=0;i<768;i++)for(int w=0;w<4;w++){
  Tape t(1791101,i,w);
  for(int j=0;j<4;j++){
   Outcome a=evaluate(t,j,j==3?array<double,3>{.55,.55,.55}:fit);
   if(j==0&&i<8)assert(abs(simulate(t,Plan{"adapt",'a'}).loss/E-a.cost())<1.e-11);
   out<<i<<','<<cases[w]<<','<<tag[j]<<','<<a.cost()<<','<<a.task<<','<<a.reads<<','<<a.error<<','<<a.speed<<'\n';
  }
 }
 cout<<"768 paired replicates"<<endl;
 return 0;
}
