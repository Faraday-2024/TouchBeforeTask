#pragma once
#include "link.hpp"
constexpr int Terms=82;
constexpr int U=33;
const vector<string> cores={"stable","pair","xor2","xor3","twin","weak","meter"};
const vector<string> tactics={"even","odd","fixed","uniform","open","old","gate","wait"};
struct Parity{
 int mask,key;
 bool test(int x)const{return bits(mask&x)%2==key;}
};
struct Atlas{
 array<Parity,Terms> terms;
 array<array<int,Terms>,X> on{};
 array<vector<int>,G> included;
 vector<int> available,odd,held;
 Atlas(){
  int n=0;
  for(int d=1;d<=3;d++)for(int s=1;s<X;s++)if(bits(s)==d)for(int b=0;b<2;b++)terms[n++]={s,b};
  assert(n==Terms);
  for(int x=0;x<X;x++){
   for(int j=0;j<Terms;j++)on[x][j]=terms[j].test(x);
   for(int g=0;g<G;g++)if(catalog.clauses[g].applies(x))included[g].push_back(x);
   if(bits(x)%2==0)available.push_back(x);
   else if(!(x&1)){odd.push_back(x);available.push_back(x);}
   else held.push_back(x);
  }
  assert(held.size()==16&&available.size()==48&&odd.size()==16);
 }
} atlas;
struct PairRecord{
 int x,y,z;
};
struct Real{
 int w,ix=-1,mask=0,key;
 double flip(int x,bool meter=false)const{
  if(w==0||(w==6&&!meter))return oldRate;
  bool b=w==1?((x&mask)==(key&mask)):(bits(x&mask)%2==key);
  return b?(w==5?.45:.85):oldRate;
 }
 Real(int seed,int i,int world):w(world){
  mt19937_64 g(uint64_t(seed)*1200037+i);
  key=int(unit(g)*64);
  int size=w<3?2:3;
  while(bits(mask)<size)mask|=1<<int(unit(g)*F);
  if(w==4)mask^=63;
  if(w>=2){key%=2;for(int j=0;j<Terms;j++)if(atlas.terms[j].mask==mask&&atlas.terms[j].key==key)ix=j;}
 }
};
struct Stimulus{
 array<int,8> xs{},early{};
 int winner;double u,h[8],design;
 Stimulus(mt19937_64 &g){
  double best=-1;winner=-1;
  for(int j=0;j<8;j++){
   xs[j]=catalog.even[int(unit(g)*32)];
   early[j]=count8(g,unit(g)<.5?safe:danger);
   double v=abs(signal(early[j]));if(v>best+1.e-15){best=v;winner=j;}
  }
  u=unit(g);
  for(double &k:h)k=unit(g);
  design=unit(g);
 }
 PairRecord pair(const Real& env,int chosen=-1)const{
  int x=chosen<0?xs[winner]:chosen,y=early[winner];
  // conditional late state after integrating out the unobserved early state
  bool z=u<late(env.flip(x,true),y);int count=0;
  for(double k:h)count+=k<(z?safe:danger);
  return {x,y,count};
 }
};
struct Counts{
 array<array<double,U>,X> v{},slope{};
 void see(int x,double product){
  const double denom=1.+(1-2*oldRate)*product;
  for(int j=0;j<U;j++){
   double weight=1.+(1-2.*j/(U-1))*product;
   v[x][j]+=log(weight/denom);
   slope[x][j]-=2.*product/weight;
  }
 }
 double upper()const{
  double bound=0.;
  for(auto &set:atlas.included){
   array<double,U> p{},d{};
   for(int x:set)for(int k=0;k<U;k++){p[k]+=v[x][k];d[k]+=slope[x][k];}
   // Each tangent bounds the concave log likelihood on its interval.
   // Its own maximum on that interval is attained at an endpoint.
   for(int k=0;k<U-1;k++){
    double left=p[k]+max(0.,d[k])/(U-1);
    double right=p[k+1]-min(0.,d[k+1])/(U-1);
    bound=max(bound,min(left,right));
   }
  }
  return bound;
 }
};
struct Extended{
 Learner base;
 array<double,Terms*3> w;
 Counts c;
 double logEvidence=0,margin=0,peak=-1.e9;
 int n=0,hit=0;
 Extended(){w.fill(1./w.size());}
 void see(PairRecord a){
  base.record(a.x,a.y,a.z);
  double h=signal(a.y)*signal(a.z);
  c.see(a.x,h);
  double denom=1+(1-2*oldRate)*h;
  double delta[3];
  for(int j=0;j<3;j++)delta[j]=(1+(1-2*masses[j])*h)/denom;
  double sum=0;
  for(int j=0;j<Terms;j++){
   if(atlas.on[a.x][j])for(int k=0;k<3;k++)w[3*j+k]*=delta[k];
   sum+=w[3*j]+w[3*j+1]+w[3*j+2];
  }
  logEvidence+=log(sum);
  for(auto &p:w)p/=sum;
  ++n;
  if(n>=128&&n%4==0){
   margin=logEvidence-c.upper();peak=max(peak,margin);
   if(!hit&&margin>=log(20.))hit=n;
  }
 }
 ForecastPair predict(int x)const{
  double mu=oldRate,m2=oldRate*oldRate;
  for(int j=0;j<Terms;j++)if(atlas.on[x][j])for(int k=0;k<3;k++){
   mu+=(masses[k]-oldRate)*w[j*3+k];
   m2+=(masses[k]*masses[k]-oldRate*oldRate)*w[j*3+k];
  }
  return {mu,max(0.,m2-mu*mu)};
 }
 int best()const{
  int ix=-1;double top=-1;
  for(int j=0;j<Terms;j++){
   double p=w[j*3]+w[j*3+1]+w[j*3+2];if(p>top+1.e-14){top=p;ix=j;}
  }
  return ix;
 }
 bool use(string strategy)const{return strategy=="open"||(strategy!="old"&&hit);}
 int choose(string strategy,double u)const{
  if(strategy=="fixed")return atlas.odd[0];
  if(strategy=="odd")return atlas.odd[int(u*atlas.odd.size())];
  if(strategy=="uniform")return atlas.available[int(u*atlas.available.size())];
  bool extended=use(strategy);
  int ix=-1;double best=-1;
  for(int x:atlas.available){
   if((strategy=="even"||(strategy=="wait"&&!hit))&&bits(x)%2==1)continue;
   double value=extended?predict(x).var:base.forecast(x).var;
   if(value>best+1.e-14){ix=x;best=value;}
  }
  assert(ix>=0);return ix;
 }
};
struct Result{
 double task=0,mse=0,sign=0,oracle=0,minvar=0,blind=0,old=0;
};
Result evaluate(const Real& env,const Extended &m,bool expand){
 Result r;
 for(int x:atlas.held){
  double truth=env.flip(x);
  auto f=expand?m.predict(x):m.base.forecast(x);
  double p=f.mean;
  bool invert=p>.5;
  r.sign+=(invert==(truth>.5))/16.;
  r.task+=.16*(.5-(invert?-1.:1.)*(.5-truth)*catalog.baseLoss)/16.;
  r.oracle+=.16*(.5-abs(.5-truth)*catalog.baseLoss)/16.;
  r.old+=.16*(.5-(.5-truth)*catalog.baseLoss)/16.;
  r.mse+=pow(p-truth,2)*catalog.power/16.;
  r.minvar+=f.var/16.;
  r.blind+=((p>.35)&&(p<.65))/16.;
 }
 return r;
}
