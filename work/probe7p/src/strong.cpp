#include "verified.hpp"
namespace audit {
struct Gate {double enter,leave;int end,n,meter,target;};
Deal band(const Hyp& m,int h,const Gate& g){
 if(m.old>g.enter||m.newTop()>=g.leave||blocks-h<=g.end)return {};
 int j=m.best();
 if(g.target){
  double best=-1.;
  for(int i=0;i<J;i++){
   double t=m.late(i,g.meter);double var=t*(1-t);
   if(var>best+1.e-13){best=var;j=i;}
  }
 }
 return {j,g.meter,g.n,0.};
}
Result gated(const Series& tape,const Gate& g){
 Result r;Hyp m;
 r.changed=tape.cut<blocks;r.delay=r.window=blocks-tape.cut;

 for(int h=0;h<blocks;h++){
  if(h)m.advance();
  Deal a=band(m,h,g);
  if(a.n&&a.meter)r.first=min(r.first,h+1.);
  for(int k=0;k<span;k++){
   auto &x=tape.row[h*span+k];
   bool pair=k<a.n;
   int j=pair?a.j:m.best();
   bool read=pair||benefit*m.phys(j)>feeUnit;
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
  double norm=m.old;
  for(int k=0;k<J;k++)norm+=m.changed(k);
  assert(abs(norm-1.)<1.e-9);
 }
 r.solved=r.changed&&m.changed(tape.which)>=.90;r.last=m.old;
 assert(abs(r.loss-r.task-feeUnit*(r.reads+r.basic)-extra*r.ref)<1.e-7);
 return r;
}
}
using namespace audit;
int main(){
 auto prices=output("prices","block,stuck,fee,old,slot,instrument,n,gain");
 for(int h=0;h<blocks;h++)for(double doubt:{0.,.05,.1,.25,.5,.75,1.}){
  Hyp p;p.old=pow(1-rate,h);
  for(int k=0;k<J;k++){
   p.after[0][k]=(1.-doubt)*(1-p.old)/4;
   p.after[1][k]=doubt*(1-p.old)/4;
  }
  for(double bill:{.01,.0125,.015,.02,.025,.03,.04,.05,.06,.08}){
   Deal best;
   for(int j=0;j<J;j++)for(int meter=0;meter<=1;meter++)for(int n=1;n<=span;n*=2){
    double score=offer(p,blocks-h,j,meter,n,false)-(meter?n*(bill-extra):0.);
    if(score>best.value+1.e-11)best={j,meter,n,score};
   }
   prices<<h+1<<','<<doubt<<','<<bill<<','<<p.old<<','<<best.j<<','<<best.meter<<','<<best.n<<','<<best.value<<'\n';
  }
 }
 auto validation=output("strong_validation","enter,leave,skip,n,meter,target,loss");
 vector<Series> ex;ex.reserve(96);
 for(int i=0;i<96;i++)ex.emplace_back(1860101,i,0);
 Gate best{};double opt=1;
 for(double enter:{.45,.60,.75,.9})for(double leave:{.55,.75,.90,.99})for(int end:{0,4,8})for(int n:{8,16,32,64})for(int meter:{0,1})for(int goal:{0,1}){
  Gate a{enter,leave,end,n,meter,goal};double score=0;
  for(auto &x:ex)score+=gated(x,a).loss/(steps*96);
  validation<<enter<<','<<leave<<','<<end<<','<<n<<','<<meter<<','<<goal<<','<<score<<'\n';
  if(score<opt){opt=score;best=a;}
 }
 cout<<"best "<<best.enter<<" "<<best.leave<<" "<<best.end<<" "<<best.n<<" "<<best.meter<<" "<<best.target<<" loss "<<opt<<endl;
 auto data=output("strong",headline);
 for(int w:{0,1,3,4,6}){
  for(int i=0;i<512;i++){
   Series s(1866101,i,w);
   for(Scheme p:vector<Scheme>{{"choose",'v'},{"old",'l'},{"fixed",'f',1,16,1,1},{"gate",'g'}}){
    auto r=p.family=='g'?gated(s,best):test(s,p);
    data<<i<<','<<scenes[w]<<','<<p.name;r.save(data);
   }
  }
  cout<<scenes[w]<<" done"<<endl;
 }
}
