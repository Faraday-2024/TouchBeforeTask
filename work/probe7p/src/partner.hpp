#pragma once
#include "grid.hpp"
namespace slots {
using namespace watch;
constexpr int J=4,blocks=32,span=64,steps=blocks*span;
constexpr double hazard=1./6,dead=.25;
const vector<string> modes={"dead","recover","start","delay","brief","swap","spoof"};
struct Station{
 struct Reading{array<int,J> y;int z;bool safeEnd;};
 array<Reading,steps> data;
 array<int,blocks> partner;
 int cut=blocks,sign,which;
 Station(int seed,int i,int w){
  uint64_t key=uint64_t(seed)*1000003+i;
  mt19937_64 rng(key),events(key+1778009);
  which=int(J*unit(events));sign=unit(events)<.5?1:-1;
  for(int h=1;h<blocks;h++)if(unit(events)<hazard){cut=h;break;}
  if(w==0)cut=blocks;
  if(w==2)cut=0;
  if(w==3)cut=24;
  for(int h=0;h<blocks;h++){
   int r=h<cut?-1:which;
   if(w==4&&h>=cut+4)r=-1;
   if(w==5&&h>=cut+6)r=(which+1)%J;
   partner[h]=w==6?-1:r;
   for(int j=h*span;j<(h+1)*span;j++){
    array<bool,J> early;
    for(int k=0;k<J;k++)early[k]=unit(rng)<.5;
    bool idle=unit(rng)<.5;
    double f=unit(rng);
    bool seen=r<0?idle:(early[r]!=(f<.5-.45*sign));
    auto& d=data[j];
    for(int k=0;k<J;k++)d.y[k]=count8(rng,early[k]?safe:danger);
    d.z=count8(rng,seen?safe:danger);d.safeEnd=w==6?idle:seen;
   }
  }
 }
};
struct Memory{
 double closed,pending;
 array<double,J> a{},b{};
 Memory(double c=dead):closed(c),pending(1-c){}
 void flow(){
  double p=pending*hazard;pending-=p;
  for(int j=0;j<J;j++){a[j]+=p/(2*J);b[j]+=p/(2*J);}
 }
 double g(int j) const{return a[j]+b[j];}
 double d(int j) const{return a[j]-b[j];}
 void update(int j,double u){
  double z=1.+d(j)*u;
  a[j]*=1.+u;b[j]*=1.-u;
  pending/=z;closed/=z;
  for(int k=0;k<J;k++){a[k]/=z;b[k]/=z;}
 }
 double best(int skip=-1)const{
  double s=0;for(int j=0;j<J;j++)if(j!=skip)s=max(s,abs(d(j)));return s;
 }
 int arg(char c)const{
  int k=0;double m=-1;
  for(int j=0;j<J;j++){
   double q=c=='g'?g(j):c=='d'?abs(d(j)):max(a[j],b[j]);
   if(q>m+1.e-14){m=q;k=j;}
  }return k;
 }
 double largest()const{int j=arg('p');return max(a[j],b[j]);}
};
struct Count{double null,pos,neg;};
double choosePMF(int n,int k,double p){
 double c=1;
 for(int i=1;i<=k;i++)c*=double(n+1-i)/i;
 return c*pow(p,k)*pow(1-p,n-k);
}
struct Choice{int slot=-1,n=0;double gain=0;};
struct Batches{
 array<vector<Count>,span+1> table;
 vector<Count> pair;
 double cov=0;
 Batches(){
  double left=.5;
  for(int y=0;y<=B;y++){
   double plus=min(q(y),max(0.,left));
   cov+=s(y)*(2*plus-q(y));left-=plus;
   for(int z=0;z<=B;z++){
    double p=q(y)*q(z),u=factor(y,z);
    pair.push_back({p,p*(1.+u),p*(1.-u)});
   }
  }
  double x=.5+.45*cov*cov;
  for(int n=1;n<=span;n*=2)for(int i=0;i<=n;i++)
   table[n].push_back({choosePMF(n,i,.5),choosePMF(n,i,x),choosePMF(n,i,1.-x)});
 }
 double offer(const Memory& m,int j,int n,int h,bool full=false) const{
  double base=max(0.,benefit*m.best()-feeUnit);
  double other=m.best(j)*benefit,expected=0.;
  for(auto& v:(full?pair:table[n])){
   double a=m.a[j]*v.pos,b=m.b[j]*v.neg;
   double z=(1-m.g(j))*v.null+a+b;
   expected+=max(0.,max(benefit*abs(a-b),other*v.null)-feeUnit*z);
  }
  return (h-n)*(expected-base)+n*(benefit*abs(m.d(j))-2*feeUnit-base);
 }
 Choice plan(const Memory& m,int h,bool single=false)const{
  Choice r;
  for(int j=0;j<J;j++)for(int n=1;n<=span&&n<=h;n*=2){
   double val=offer(m,j,n,h,single);
   if(val>r.gain+1.e-12)r={j,n,val};
   if(single)break;
  }
  return r;
 }
} finder;
struct Method{string name;char type;int start=0,length=1;double stop=.9;};
struct Ledger{
 double loss=0,wrong=0,early=0,paired=0,used=0,falseUse=0,alarm=0,got=0,bad=0,
        solved=0,tail=0,confidence=0,closed=0,coverage=0,finalCorrect=0;
 int first=blocks+1,last=0,batches=0;
 string row()const=delete;
 void write(ostream& out)const{
  out<<','<<loss/steps<<','<<wrong/steps<<','<<(loss-wrong)/steps<<','<<early/steps<<','<<paired/steps
     <<','<<used/steps<<','<<falseUse/steps<<','<<alarm<<','<<got<<','<<bad<<','<<solved<<','<<tail/(4*span)<<','<<confidence
     <<','<<closed<<','<<coverage<<','<<finalCorrect<<','<<first<<','<<last<<','<<batches<<'\n';
 }
};
const string labels="rep,world,policy,loss,task,fee,early,late,used,falseUse,alarm,found,wrong,solved,tail,confidence,deadProb,possible,located,first,last,batches";
Ledger run(const Station& tape,const Method& policy,ostream* trace=nullptr){
 Ledger l;Memory m(policy.type=='h'?0:dead);
 int cursor=0;char c=policy.type;
 auto assess=[&](int truth,bool final){
  int k=m.arg('p');
  bool ok=truth==k&&m.d(k)*tape.sign>0;
  bool sure=m.largest()>=.9;
  if(sure){
   if(truth<0)l.alarm=1;
   else if(ok)l.got=1;
   else l.bad=1;
  }
  if(final){
   l.solved=sure&&ok;l.finalCorrect=ok;
   l.confidence=m.largest();l.closed=m.closed;l.coverage=truth>=0;
  }
 };
 for(int h=0;h<blocks;h++){
  if(h>0)m.flow();
  assess(tape.partner[h],false);
  Choice buy;
  if(c=='v'||c=='h'||c=='s'||c=='p')buy=finder.plan(m,min(steps-h*span,c=='s'?512:steps),c=='p');
  else if(c!='n'&&h>=policy.start&&m.largest()<policy.stop)
   buy={c=='g'?m.arg('g'):cursor%J,policy.length,0};
  if(buy.n){
   l.first=min(l.first,h+1);l.last=h+1;l.batches++;
   cursor+=c=='a'?buy.n:1;
  }
  if(trace)*trace<<h+1<<','<<tape.partner[h]<<','<<tape.sign<<','<<m.closed<<','<<m.pending<<','<<m.largest()<<','<<buy.slot<<','<<buy.n<<','<<buy.gain;
  for(int k=0;k<span;k++){
   auto &x=tape.data[span*h+k];
   bool pair=k<buy.n;
   int j=pair?((buy.slot+(c=='a'?k:0))%J):m.arg('d');
   bool read=pair||benefit*abs(m.d(j))>feeUnit;
   bool act=read&&((m.d(j)>=0)==(s(x.y[j])>0));
   double wrong=price*(act!=x.safeEnd);
   double cost=wrong+feeUnit*(int(read)+int(pair));
   l.loss+=cost;l.wrong+=wrong;l.early+=read;l.paired+=pair;
   if(h>=blocks-4)l.tail+=cost;
   if(read&&!pair){l.used++;if(tape.partner[h]<0)l.falseUse++;}
   if(pair)m.update(j,factor(x.y[j],x.z));
  }
  if(trace)*trace<<','<<m.closed<<','<<m.largest()<<','<<l.loss<<'\n';
  double norm=m.pending+m.closed;
  for(int j=0;j<J;j++)norm+=m.g(j);
  assert(abs(norm-1.)<1.e-8);
 }
 assess(tape.partner.back(),true);
 assert(abs(l.loss-l.wrong-feeUnit*(l.early+l.paired))<1.e-7);
 return l;
}
}
