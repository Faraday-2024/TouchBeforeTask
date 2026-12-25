#pragma once
#include "grid.hpp"
namespace watch {
const vector<string> worlds={"never","recover","brief","renew","pulse","early","reverse","fast","spoof"};
struct Obs{int y,z,anchor;bool safeOutcome;int state,reported;double coin;};
struct Tape{
 array<Obs,N> t;
 int cut,side;
 double phase;
 Tape(int seed,int i,int w){
  uint64_t id=uint64_t(seed)*1000003+i;
  mt19937_64 rng(id),event(id+1729871),roll(id+7391713);
  phase=unit(roll);cut=256+int(384*unit(event));side=unit(event)<.5?1:-1;
  int a=0,b=side;
  for(int e=0;e<N;e++){
   const double u=unit(event),c=unit(event);
   if(e>0&&u<tau)a=a?0:(c<.5?1:-1);
   if(e>0&&u<1./12)b=-b;
   int r=0;
   switch(w){
    case 1:case 8:r=e>=cut?side:0;break;
    case 2:r=e>=cut&&e<cut+128?side:0;break;
    case 3:r=a;break;
    case 4:r=e>=cut&&e<cut+24?side:0;break;
    case 5:r=side;break;
    case 6:r=e<cut?side:(e>=cut+64?-side:0);break;
    case 7:r=b;break;
   }
   int truth=w==8?0:r;
   bool early=unit(rng)<.5;double f=unit(rng);
   bool late=early!=(f<(.5-.45*r)),real=early!=(f<(.5-.45*truth));
   int y=count8(rng,early?safe:danger);
   int z=count8(rng,late?safe:danger);
   int anchor=count8(rng,real?safe:danger);
   t[e]={y,z,anchor,real,truth,r,unit(roll)};
  }
 }
};
struct Rule{
 string name;char which;
 int gap=1,len=1;double g=.20,clear=.50,unc=.70;
};
struct Order{int y=-1,z=-1;bool act=false;};
struct Receipt{bool read=false,pair=false;};
using Diary=array<Receipt,N>;
struct Score{
 double loss=0,task=0,value=0,early=0,late=0,restart=0,trigger=0,alert=0,preAlert=0,falseMass=0,preFee=0,preAlarmN=0,
        first64=0,seen64=0,act64=0,wait=64,hit=0,right=0,correct64=0,after=0,tail=0,readTail=0,blind=0,finalD=0,peak=0;
 int cut=0;
 void add(int e,Belief p,const Obs& v,bool r,bool k,bool decision,double bill){
  const double wrong=(decision!=v.safeOutcome)*.16;
  double ev=.08-(r?.072*abs(s(v.y))*v.state*(p.d>=0?1.:-1.):0.);
  double cash=wrong+bill;
  early+=r;late+=k;task+=wrong;loss+=cash;value+=ev+bill;
  if(e>=N-256){tail+=cash;readTail+=r;}
  if(v.state==0){
   bool f=(p.g+abs(p.d))*.5>=.90;
   if(f)alert=1;
   falseMass+=f;
   if(e<cut){preFee+=bill;if(f)preAlert=1;preAlarmN+=f;}
  }
  peak=max(peak,(p.g+abs(p.d))*.5);
  if(e>=cut&&e<cut+64){
   first64+=cash;seen64+=k;act64+=r;
   bool solved=v.state!=0&&p.d*v.state>0&&(p.g+abs(p.d))*.5>=.75;
   correct64+=solved;
   if(k&&!hit){hit=1;wait=e-cut;}
   if(k)restart=1;
   if(solved)right=1;
  }
  if(e>=cut)after+=cash;
  if(!r)blind++;
  else if(blind>0)trigger=1;
  finalD=p.d;
 }
 void row(ostream& f)const{
  f<<','<<cut+1<<','<<loss/N<<','<<task/N<<','<<(loss-task)/N<<','<<early/N<<','<<late/N<<','<<value/N<<','<<alert<<','<<preAlert
   <<','<<falseMass/N<<','<<preFee/cut<<','<<first64/64<<','<<seen64/64<<','<<act64/64<<','<<wait<<','<<restart<<','<<right
   <<','<<correct64/64<<','<<after/(N-cut)<<','<<tail/256<<','<<readTail/256<<','<<trigger<<','<<peak<<'\n';
 }
};
const string header="rep,world,policy,cut,loss,task,fee,early,late,expect,alarm,prealarm,falseShare,preFee,loss64,late64,early64,wait,seen,right,correct64,after,tail,tailRead,reopen,peak";
bool valueNow(const Belief &p){return benefit*abs(p.d)>feeUnit;}
Score simulate(const Tape& tape,Rule rule,const Policy& dp,Diary* record=nullptr,const Diary* fixed=nullptr,ostream* trace=nullptr){
 Belief p;Score sc;sc.cut=tape.cut;
 for(int e=0;e<N;e++){
  auto &v=tape.t[e];bool read=false,force=false,check=false;
  char c=rule.which;
  if(c=='p'||c=='b')force=(e+int(tape.phase*rule.gap))%rule.gap<rule.len;
  if(c=='r')force=v.coin<1./rule.gap;
  if(c=='x')read=(*fixed)[e].read;
  else if(c=='d')read=dp.read(p);
  else if(c=='n')read=false;
  else if(c=='o')read=valueNow(p);
  else if(c=='a'||c=='e'||c=='s')read=true;
  else read=force||valueNow(p)||(c=='g'&&p.g>=rule.g);
  bool act=false;
  if(read){
   act=(p.d>=0)==(s(v.y)>0);
   if(c=='x')check=(*fixed)[e].pair;
   else if(c=='d'||c=='e'||c=='o')check=dp.check(p,v.y);
   else if(c=='a')check=true;
   else if(c=='s'){
    double threshold=(1-p.g)>.08?.65:.55;
    check=abs(s(v.y))*sqrt(sqrt(max(0.,1.-p.d*p.d)))>=threshold;
   }else check=force||(abs(p.d)<rule.unc&&abs(s(v.y))>=rule.clear);
  }
  assert(!check||read);
  sc.add(e,p,v,read,check,act,feeUnit*(int(read)+int(check)));
  if(record)(*record)[e]={read,check};
  if(trace)*trace<<e+1<<','<<p.g<<','<<p.d<<','<<dp.margin(p)<<','<<read<<','<<check<<','<<(read?v.y:-1)<<','<<(check?v.z:-1)<<','<<act<<','<<v.state<<'\n';
  p.advance(check?factor(v.y,v.z):0.);
  assert(abs(p.d)<=p.g+1.e-10&&p.g<=1.+1.e-10);
 }
 assert(abs(sc.loss-sc.task-feeUnit*(sc.early+sc.late))<1.e-7);
 return sc;
}
}

