#pragma once
#include "partner.hpp"
namespace audit {
using namespace slots;
const vector<string> scenes={"mixed","stable","clear","lag","both","gone","late"};
constexpr double rate=1./16,extra=.025;
struct Series {
 struct Data{int y[J],z[2];bool result;};
 Data row[steps];
 int cut=blocks,which;
 bool stuck,shared;
 Series(int seed,int i,int w){
  uint64_t id=uint64_t(seed)*1000003+i;
  mt19937_64 rng(id),event(id+6107123);
  int newSlot=1+int(unit(event)*3);
  which=unit(event)<.25?0:newSlot;
  stuck=unit(event)<.5;shared=w==4;
  for(int h=1;h<blocks;h++)if(unit(event)<rate){cut=h;break;}
  if(w==1)cut=blocks;
  if(w>=2){
   cut=w==6?26:6+int(11*unit(event));
   which=w==5?0:newSlot;stuck=w!=2;
  }
  for(int i=0;i<steps;i++){
   auto &d=row[i];bool x[J];
   for(int j=0;j<J;j++)x[j]=unit(rng)<.5;
   bool idle=unit(rng)<.5,flip=unit(rng)<.05;
   bool old=x[0]!=flip;
   d.result=i<cut*span?old:(which?(x[which]!=flip):idle);
   bool seen[2]={stuck?old:d.result,shared?old:d.result};
   for(int j=0;j<J;j++)d.y[j]=count8(rng,x[j]?safe:danger);
   for(int k=0;k<2;k++)d.z[k]=count8(rng,seen[k]?safe:danger);
  }
 }
};
struct Hyp{
 double old=1;
 // c=0 gives a working meter, c=1 a lagging meter. j=0 means no surviving link.
 double after[2][J]{};
 void advance(){
  for(auto& r:after)for(double &q:r)q+=old*rate/8;
  old*=1.-rate;
 }
 double phys(int j)const{return j==0?old:after[0][j]+after[1][j];}
 double late(int j,int meter)const{
  if(meter)return phys(j);
  if(j==0)return old+accumulate(after[1],after[1]+J,0.);
  return after[0][j];
 }
 void see(int j,int meter,double u){
  double norm=1.+late(j,meter)*u;
  old*=(1.+(j==0?u:0.))/norm;
  for(int c=0;c<2;c++)for(int k=0;k<J;k++){
   bool link=(!meter&&c==1)?j==0:(k>0&&k==j);
   after[c][k]*=(1.+(link?u:0.))/norm;
  }
 }
 int best()const{int k=0;for(int j=1;j<J;j++)if(phys(j)>phys(k)+1.e-13)k=j;return k;}
 double changed(int k)const{return after[0][k]+after[1][k];}
 double newTop()const{
  double a=0.;for(int j=0;j<J;j++)a=max(a,changed(j));return a;
 }
};
struct Deal{int j=0,meter=0,n=0;double value=0;};
struct Scheme{string name;char family;int gap=0,n=0,meter=0,target=0;};
double later(double old,double alt,double mass,int h,int n){
 // No more tests: predict all future blocks using only the present posterior.
 double sum=0;
 for(int k=0;k<h;k++){
  sum+=(k==0?span-n:span)*max(0.,benefit*max(old,alt)-feeUnit*mass);
  alt+=.25*rate*old;old*=1.-rate;
 }
 return sum;
}
double altPeak(const Hyp& p,int omit=-1){
 double v=0;for(int k=1;k<J;k++)if(k!=omit)v=max(v,p.phys(k));return v;
}
// Corrected forecast, summed over nine possible physical / instrument states.
double offer(const Hyp& p,int h,int j,int meter,int n,bool full){
 double future=later(p.old,altPeak(p),1.,h,0);
 double price=feeUnit+(meter?extra:feeUnit);
 double sum=n*(benefit*p.phys(j)-price)-future;
 double total=0;
 for(auto& v:(full?finder.pair:finder.table[n])){
  double a=p.old*(j==0?v.pos:v.null);
  double mass=a,b=0;
  for(int k=0;k<J;k++){
   double working=p.after[0][k]*((k>0&&k==j)?v.pos:v.null);
   bool followsOld=!meter;
   bool related=followsOld?(j==0):(k>0&&j==k);
   double lag=p.after[1][k]*(related?v.pos:v.null);
   mass+=working+lag;
   if(k>0)b=max(b,working+lag);
  }
  total+=mass;
  sum+=later(a,b,mass,h,n);
 }
 assert(abs(total-1.)<1.e-8);
 return sum;
}
Deal plan(const Hyp& p,int h,char c){
 Deal best;
 for(int j=0;j<J;j++)for(int meter=0;meter<=1;meter++){
  if((c=='o'&&meter)||(c=='a'&&!meter))continue;
  double probability=p.late(j,meter);
  if(probability<1.e-14||probability>1.-1.e-14)continue;
  for(int n=1;n<=span;n*=2){
   double sum=offer(p,h,j,meter,n,c=='p');
   if(sum>best.value+1.e-11)best={j,meter,n,sum};
   if(c=='p')break;
  }
 }
 return best;
}
Deal routine(const Hyp& m,int b,const Scheme& s){
 if(!b||(b%s.gap)||m.newTop()>=.99)return {};
 int k=b/s.gap-1;
 int meter=s.meter==2?k%2:s.meter;
 int j=m.best();
 if(m.phys(j)*benefit<=feeUnit)j=k%J;
 if(s.target==1){
  double high=-1;
  for(int i=0;i<J;i++){
   double q=m.late(i,meter);double score=q*(1.-q);
   if(score>high+1.e-13){j=i;high=score;}
  }
 }
 return {j,meter,s.n,0};
}
const string headline="rep,world,policy,loss,task,fee,early,normal,anchor,alarm,changed,found,solved,delay,window,tail,preAnchor,postAnchor,first,oldFinal";
struct Result{
 double loss=0,task=0,reads=0,basic=0,ref=0,alarm=0,changed=0,found=0,solved=0,
        delay=0,window=0,tail=0,before=0,after=0,first=blocks+1,last=0;
 void save(ostream& f)const{
  f<<','<<loss/steps<<','<<task/steps<<','<<(loss-task)/steps<<','<<reads/steps<<','<<basic/steps<<','<<ref/steps
   <<','<<alarm<<','<<changed<<','<<found<<','<<solved<<','<<delay<<','<<window<<','<<tail/(4*span)<<','<<before/steps<<','<<after/steps<<','<<first<<','<<last<<'\n';
 }
};
Result test(const Series& tape,const Scheme& s,ostream *tr=nullptr){
 Result r;Hyp m;
 r.changed=tape.cut<blocks;r.delay=r.window=blocks-tape.cut;
 char c=s.family;
 for(int h=0;h<blocks;h++){
  if(h)m.advance();
  Deal a;
  if(c=='f')a=routine(m,h,s);
  if(c=='v'||c=='a'||c=='o'||c=='p')a=plan(m,blocks-h,c);
  if(tr)*tr<<h+1<<','<<tape.cut+1<<','<<tape.which<<','<<tape.stuck<<','<<m.old<<','<<a.j<<','<<a.meter<<','<<a.n<<','<<a.value;
  if(a.n&&a.meter)r.first=min(r.first,h+1.);
  for(int k=0;k<span;k++){
   auto &x=tape.row[h*span+k];
   bool pair=k<a.n;
   int j=pair?a.j:(c=='l'?0:m.best());
   bool read=pair||c=='l'||(c!='n'&&benefit*m.phys(j)>feeUnit);
   bool act=read&&watch::s(x.y[j])>0;
   double wrong=.16*(act!=x.result);
   double cost=wrong+read*feeUnit+pair*(a.meter?extra:feeUnit);
   r.task+=wrong;r.loss+=cost;r.reads+=read;
   if(h>=blocks-4)r.tail+=cost;
   if(pair){
    m.see(j,a.meter,factor(x.y[j],x.z[a.meter]));
    if(a.meter){r.ref++;(h<tape.cut?r.before:r.after)++;}else r.basic++;
   }
  }
  if(h<tape.cut&&m.old<=.10)r.alarm=1.;
  if(h>=tape.cut&&!r.found&&m.old<=.10){r.found=1;r.delay=h-tape.cut+1;}
  if(tr)*tr<<','<<m.old<<','<<m.best()<<','<<m.newTop()<<','<<r.loss<<'\n';
  double norm=m.old;
  for(int k=0;k<J;k++)norm+=m.changed(k);
  assert(abs(norm-1.)<1.e-9);
 }
 r.solved=r.changed&&m.changed(tape.which)>=.90;r.last=m.old;
 assert(abs(r.loss-r.task-feeUnit*(r.reads+r.basic)-extra*r.ref)<1.e-7);
 return r;
}
}
