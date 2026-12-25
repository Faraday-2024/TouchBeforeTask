#pragma once
#include "clock.hpp"
constexpr int X=64,F=6,G=73,Amp=3,R=1+3*G;
constexpr double oldRate=.05;
const vector<string> settings={"stable","single","pair","weak","triple","xor","fake"};
const vector<string> options={"disagree","clear","random","chase","unclear"};
double q0(int y){return .5*(obs.a[y]+obs.b[y]);}
double signal(int y){return (obs.a[y]-obs.b[y])/(obs.a[y]+obs.b[y]);}
double late(double flip,int y){return .5+(.5-flip)*signal(y);}
double probability(double p,int y){return obs.b[y]+(obs.a[y]-obs.b[y])*p;}
int bits(int x){return __builtin_popcount((unsigned)x);}
const double masses[]={.40,.70,.95};
struct Clause{
 int mask,val;
 bool applies(int x)const{return (x&mask)==val;}
};
struct Schema{
 array<Clause,G> clauses{};
 array<double,R> init{};
 array<array<double,R>,X> rate{};
 array<int,X/2> even{},odd{};
 double factor[2][B+1][B+1][4]{};
 double power=0,baseLoss=0;
 Schema(){
  int count=0,n=0,m=0;
  for(int d=0;d<=2;d++)for(int s=0;s<X;s++)if(bits(s)==d)
   for(int v=0;v<X;v++)if((v&s)==v)clauses[count++]={s,v};
  assert(count==G);
  init[0]=.5;
  for(int g=0;g<G;g++){
   int d=bits(clauses[g].mask);
   int size=d==0?1:(d==1?12:60);
   for(int k=0;k<Amp;k++)init[1+3*g+k]=.5/(3*size*Amp);
  }
  assert(abs(accumulate(init.begin(),init.end(),0.)-1)<1.e-12);
  for(int x=0;x<X;x++){
   if(bits(x)%2)odd[m++]=x;else even[n++]=x;
   rate[x][0]=oldRate;
   for(int h=1;h<R;h++)rate[x][h]=clauses[(h-1)/3].applies(x)?masses[(h-1)%3]:oldRate;
  }
  assert(n==32&&m==32);
  for(int j=0;j<=B;j++){
   power+=q0(j)*pow(signal(j),2);baseLoss+=q0(j)*abs(signal(j));
  }
 }
} catalog;
struct Case{
 int x=0,y=0,z=0;
 bool truth=false;
};
struct Config{
 int world,key,mask,target;
 double flip(int x,bool reported=false)const{
  if(world==0||(world==6&&!reported))return oldRate;
  bool hit=world==5?(bits((x^key)&mask)%2==1):((x&mask)==(key&mask));
  return hit?(world==3?.45:.85):oldRate;
 }
 Config(int seed,int rep,int w):world(w),target(-1){
  mt19937_64 rg(uint64_t(seed)*3000119+rep);
  key=int(unit(rg)*X);mask=0;
  int d=world==1?1:(world==4?3:2);
  while(bits(mask)<d)mask|=1<<int(unit(rg)*F);
  if(w==1||w==2||w==3)for(int g=0;g<G;g++){
   if(catalog.clauses[g].mask==mask&&catalog.clauses[g].val==(mask&key))target=g;
  }
 }
 Case draw(mt19937_64& rng,bool held=false)const{
  int x=(held?catalog.odd:catalog.even)[int(32*unit(rng))];
  bool early=unit(rng)<.5;
  double u=unit(rng);bool actual=early!=(u<flip(x));
  bool instrument=early!=(u<flip(x,true));
  int y=count8(rng,early?safe:danger);
  int z=count8(rng,instrument?safe:danger);
  return {x,y,z,actual};
 }
};
using Batch=array<Case,8>;
struct Samples{
 Config env;
 vector<Batch> rounds;array<Case,512> test{};
 vector<int> random;
 Samples(int seed,int rep,int world,int steps):env(seed,rep,world),rounds(steps),random(steps){
  mt19937_64 g(uint64_t(seed)*1000003+rep),held(uint64_t(seed)*4000037+rep);
  for(int j=0;j<steps;j++){
   for(auto& item:rounds[j])item=env.draw(g);
   random[j]=int(unit(g)*8);
  }
  for(auto& item:test)item=env.draw(held,true);
 }
};
struct ForecastPair{
 double mean,var;
};
struct Learner{
 array<double,R> w=catalog.init;
 double logLR=0,peak=0,nll=0;
 int hit=0,readings=0,corrupt=0;
 ForecastPair forecast(int x)const{
  double mean=0,m2=0;
  const auto &r=catalog.rate[x];
  for(int h=0;h<R;h++){double q=r[h]*w[h];mean+=q;m2+=r[h]*q;}
  return {mean,max(0.,m2-mean*mean)};
 }
 int choose(const Batch& b,const string &name,int random)const{
  if(name=="random")return random;
  int best=-1;double hi=-1.e50;
  for(int j=0;j<8;j++){
   auto &o=b[j];double v=abs(signal(o.y));
   if(name=="disagree")v*=v*forecast(o.x).var;
   if(name=="chase")v*=forecast(o.x).mean-oldRate;
   if(name=="unclear")v=-v;
   if(v>hi+1.e-15){best=j;hi=v;}
  }
  return best;
 }
 // Only identity, first count, selected second count. No truth labels.
 void record(int x,int y,int z){
  const double old=probability(late(oldRate,y),z);
  double sum=0,other=0,prev=0;
  for(int h=1;h<R;h++)prev+=w[h];
  for(int h=0;h<R;h++){
   double p=late(catalog.rate[x][h],y);
   w[h]*=probability(p,z);
   sum+=w[h];if(h>0)other+=w[h];
  }
  logLR+=log(other/(old*prev));peak=max(peak,logLR);
  nll-=log(sum);
  for(auto& a:w)a/=sum;
  readings++;
  if(!hit&&logLR>=log(20.))hit=readings;
  assert(abs(log((1.-w[0]+1.e-18)/(w[0]+1.e-300))-logLR)<1.e-5||w[0]>.999999||w[0]<1.e-270);
 }
 int identify()const{
  double best=-1;int ix=-1;
  for(int g=0;g<G;g++){
   double p=0;for(int k=0;k<3;k++)p+=w[1+3*g+k];
   if(p>best){best=p;ix=g;}
  }
  return ix;
 }
};
struct Eval{
 double mse=0,task=0,oracle=0,old=0,match=0,emp=0,brier=0;
};
template<class Predictor>
Eval assess(const Samples& s,Predictor predict){
 Eval e;array<double,X> f{};
 for(int x:catalog.odd){
  double r=s.env.flip(x);f[x]=predict(x);double p=f[x];
  e.mse+=pow(p-r,2)/32;
  e.task+=.16*(.5-(p<=.5?1.:-1.)*(.5-r)*catalog.baseLoss)/32;
  e.oracle+=.16*(.5-abs(.5-r)*catalog.baseLoss)/32;
  e.old+=.16*(.5-(.5-r)*catalog.baseLoss)/32;
  e.match+=((p>.5)==(r>.5))/32.;
 }
 for(auto &obj:s.test){
  double p=late(f[obj.x],obj.y);
  bool open=p>.5;
  e.emp+=.16*(open!=obj.truth)/s.test.size();
  e.brier+=pow(p-obj.truth,2)/s.test.size();
 }
 return e;
}
double trainingFee(int base,int chosen,int horizon=4096){
 return fee*(base+chosen)/(H*horizon);
}
