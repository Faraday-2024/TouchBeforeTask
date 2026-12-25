#pragma once
#include "link.hpp"
constexpr int E=1024, Q=6;
constexpr double costs=.01;
constexpr array<double,Q> speeds={0.,1./512,1./128,1./32,1./8,.25};
const vector<double> hs={0.,1./2048,1./1024,1./512,.003,.004,.006,1./128,.01,.015,.02,.025,1./32,.04,.05,.06,.07,.08,.09,.10,1./8,.15,.18,.22,.25};
const vector<int> gaps={1,2,3,4,6,8,12,16,24,32,48,64,96,128};
const vector<string> cases={"stable","slow","medium","fast","accelerate","settle","blip","fake"};
inline double step(double p,double rate){return p+rate*(1-2*p);}
inline double direction(int y,int z){return .9*signal(y)*signal(z);}
struct Solve{
 int size;double h;
 vector<array<bool,B+1>> buy;
 vector<double> value;
 Solve(double rate,int n=400,int horizon=64):size(n),h(rate),buy(n+1),value(n+1,0.){
  struct Move{double wt,x;int k;};
  vector<array<array<Move,B+1>,B+1>> points(n+1);
  for(int j=0;j<=n;j++)for(int y=0;y<=B;y++)for(int z=0;z<=B;z++){
   double p=double(j)/n,s=direction(y,z),mass=1.+(1-2*p)*s;
   double pos=clamp(n*step(p*(1-s)/mass,h),0.,double(n));
   int k=min(n-1,int(pos));points[j][y][z]={q0(z)*mass,pos-k,k};
  }
  vector<double> next(n+1);
  for(int frame=0;frame<horizon;frame++){
   for(int j=0;j<=n;j++){
    double p=double(j)/n;double loc=clamp(n*step(p,h),0.,double(n));int a=min(n-1,int(loc));
    double wait=value[a]+(loc-a)*(value[a+1]-value[a]);
    double v=.144*catalog.baseLoss*min(p,1-p);
    for(int y=0;y<=B;y++){
     double pay=costs;
     for(auto r:points[j][y])pay+=r.wt*(value[r.k]+r.x*(value[r.k+1]-value[r.k]));
     buy[j][y]=pay<wait-1.e-11;
     if(frame==0)assert(!buy[j][y]);
     v+=q0(y)*min(wait,pay);
    }
    next[j]=v;
   }
   value.swap(next);
  }
 }
 bool check(double p,int y)const{return buy[clamp(int(p*size+.5),0,size)][y];}
};
vector<Solve> policy;
int nearSpeed(double h){
 auto it=lower_bound(hs.begin(),hs.end(),h);
 if(it==hs.end())return hs.size()-1;
 if(it==hs.begin())return 0;
 return int(it-hs.begin())-(h-*(it-1)<=*it-h);
}
struct HMM{
 array<double,Q> p{},w{};double mean=0,speed;
 int fixed;
 HMM(int f):fixed(f){
  w.fill(1./Q);speed=accumulate(speeds.begin(),speeds.end(),0.)/Q;
  if(f>=0)speed=hs[f];
 }
 void update(double s){
  if(fixed>=0){
   mean=step(mean*(1.-s)/(1.+s*(1-2.*mean)),speed);return;
  }
  double sum=0;mean=0;speed=0;
  for(int j=0;j<Q;j++){
   double likelihood=1.+s*(1.-2*p[j]);
   w[j]*=likelihood;
   p[j]=step(p[j]*(1.-s)/likelihood,speeds[j]);
   sum+=w[j];mean+=p[j]*w[j];speed+=w[j]*speeds[j];
  }
  double inv=1./sum;for(double &b:w)b*=inv;
  mean*=inv;speed*=inv;
 }
};
using Calendar=array<bool,E>;
struct Entry{int y,z;bool dangerB,safeLater;double coin,stamp;};
struct Tape{
 array<Entry,E> events{};
 double phase;
 Tape(int seed,int rep,int w){
  mt19937_64 g(uint64_t(seed)*1000003+rep);
  bool b=false;phase=unit(g);
  int when=448+int(129*unit(g));
  for(int e=0;e<E;e++){
   double r=w==1?1./192:w==2||w==7?1./48:w==3?1./12:0.;
   if(w==4&&e>=512)r=1./12;
   if(w==5&&e<512)r=1./12;
   double u=unit(g);if(e>0&&u<r)b=!b;
   if(w==6)b=e>=when&&e<when+24;
   bool actual=w==7?false:b;
   bool early=unit(g)<.5;
   double q=unit(g);
   bool lateTrue=early!=(q<(actual?.95:.05));bool lateSeen=early!=(q<(b?.95:.05));
   int y=count8(g,early?safe:danger);
   int z=count8(g,lateSeen?safe:danger);
   double coin=unit(g);
   events[e]={y,z,actual,lateTrue,coin,direction(y,z)};
  }
 }
};
struct Plan{string name;char style;int param=0;};
struct Metrics{
 double loss=0,fee=0,probe=0,late=0,early=0,mean=0,finalSpeed=0,nll=0,err=0,alarm=0,high=0,signal=0,truth=0,first=0,after=0;
 void row(ostream& f)const{
  assert(abs(loss/E-fee/E-.01)<.161);
  f<<','<<loss/E<<','<<fee/E<<','<<probe/E<<','<<late/(E/4)<<','<<early/(E/4)<<','<<mean/E<<','<<finalSpeed
   <<','<<nll/E<<','<<err/E<<','<<alarm<<','<<high/E<<','<<signal/max(1.,probe)<<','<<truth/E<<','<<first/(E/2)<<','<<after/(E/2)<<'\n';
 }
};
Metrics simulate(const Tape& tape,const Plan& pl,Calendar* recorded=nullptr,const Calendar* given=nullptr,ostream* trace=nullptr){
 HMM m(pl.style=='s'?pl.param:-1);Metrics z;
 for(int e=0;e<E;e++){
  auto &v=tape.events[e];
  int y=v.y;
  bool take=false;
  if(pl.style=='a')take=policy[nearSpeed(m.speed)].check(m.mean,y);
  if(pl.style=='s'||pl.style=='p')take=policy[pl.param].check(m.mean,y);
  if(pl.style=='g')take=(e+int(tape.phase*pl.param))%pl.param==0;
  if(pl.style=='r')take=v.coin<1./pl.param;
  if(pl.style=='c')take=abs(signal(y))>=abs(signal(pl.param))-1.e-12;
  if(pl.style=='y')take=true;
  if(pl.style=='x')take=(*given)[e];
  if(recorded)(*recorded)[e]=take;
  bool act=signal(y)*(1.-2*m.mean)>0;
  // The realized state, physical late outcome, and late readout stay outside the filter.
  double loss=costs+costs*take+.16*(act!=v.safeLater);
  z.loss+=loss;z.fee+=costs*take;z.probe+=take;
  if(e<E/2)z.first+=loss;else z.after+=loss;
  if(e<E/4)z.early+=take;
  if(e>=E*3/4)z.late+=take;
  z.mean+=m.speed;
  z.nll-=log(q0(v.z)*(1.+(1.-2*m.mean)*v.stamp));
  z.err+=((m.mean>.5)!=v.dangerB);
  z.high+=(!v.dangerB&&m.mean>=.9);if(!v.dangerB&&m.mean>=.9)z.alarm=1;
  z.signal+=take*abs(signal(y));z.truth+=v.dangerB;
  if(trace)*trace<<e+1<<','<<m.speed<<','<<m.mean<<','<<y<<','<<take<<','<<(take?v.z:-1)<<','<<v.dangerB<<','<<act<<'\n';
  m.update(take?v.stamp:0.);
 }
 z.finalSpeed=m.speed;
 return z;
}
