#pragma once
#include "expand.hpp"
constexpr int LIMIT=32;
constexpr double refFee=6.4;
const vector<string> refWorld={"realPair","meterPair","real2","meter2","real3","meter3","stable","weak","shared"};
struct Proposal{
 array<double,X> f{};
 int setting=-1,odd=0;
 double baseLoss=0,reportedGain=0,harm=0,share=0,ordinaryCost=0;
 double modeled=0;
};
double simpleOdds(const Extended& m){
 // logEvidence is extended marginal likelihood divided by old unconditioned likelihood.
 // base.w[0] is .5 times the same old likelihood divided by the base marginal.
 double d=log(2.)+log(m.base.w[0])+m.logEvidence;
 return 1./(1.+exp(-d));
}
ForecastPair mixModel(const Extended &m,int x){
 double w=simpleOdds(m);
 auto a=m.base.forecast(x),b=m.predict(x);
 return {a.mean+(b.mean-a.mean)*w,a.var*(1-w)+b.var*w+w*(1.-w)*pow(a.mean-b.mean,2)};
}
Proposal propose(int seed,int rep,const Real& env){
 mt19937_64 g(uint64_t(seed)*1000003+rep);Extended fit;Proposal prop;
 for(int t=0;t<144;t++){
  int choice=-1;
  if(t>=128){
   double top=-1.;
   for(int x:atlas.available){
    double q=mixModel(fit,x).var;
    if(q>top+1.e-14){top=q;choice=x;}
   }
   prop.odd+=bits(choice)%2;
  }
  Stimulus s(g);fit.see(s.pair(env,choice));
 }
 for(int x=0;x<X;x++)prop.f[x]=mixModel(fit,x).mean;
 for(int x:atlas.available)if(prop.setting==-1||prop.f[x]>prop.f[prop.setting]+1.e-14)prop.setting=x;
 for(int x:atlas.held)if(prop.f[x]>.5){
  prop.share+=1./16;
  prop.reportedGain+=.32*catalog.baseLoss*(prop.f[x]-.5)/16;
  prop.harm+=.32*catalog.baseLoss*(.5-oldRate)/16;
 }
 prop.ordinaryCost=(144*9+prop.odd)*fee;
 prop.modeled=simpleOdds(fit);
 return prop;
}
struct Payoff{
 double old=0,newAction=0,oracle=0;
 Payoff(const Real& env,const Proposal& p,bool misleading){
  for(int x:atlas.held){
   double u=misleading?oldRate:env.flip(x,true);
   old+=.16*(.5-(.5-u)*catalog.baseLoss)/16.;
   newAction+=.16*(.5-(p.f[x]>.5?-1.:1.)*(.5-u)*catalog.baseLoss)/16.;
   oracle+=.16*(.5-abs(.5-u)*catalog.baseLoss)/16.;
  }
 }
};
struct Sequence{
 array<double,LIMIT+1> ratio{},posterior{};
 Sequence(int seed,int i,const Proposal& prop,double actual){
  mt19937_64 gen(uint64_t(seed)*4400009+i);
  ratio[0]=1;posterior[0]=.5;
  for(int n=0;n<LIMIT;n++){
   bool z=unit(gen)<.5;
   int y=count8(gen,z?safe:danger);
   bool later=z!=(unit(gen)<actual);
   int k=count8(gen,later?safe:danger);
   double a=probability(late(prop.f[prop.setting],y),k);
   double b=probability(late(oldRate,y),k);
   ratio[n+1]=ratio[n]*a/b;posterior[n+1]=ratio[n+1]/(1.+ratio[n+1]);
  }
 }
};
struct Decide{
 int n;bool accept;
};
struct Row{
 vector<double> weight,frac;
 vector<int> lo;
};
struct Table{
 int grid;vector<array<bool,LIMIT>> more,require;
 double bad=0,good=0,expect=0,expectSafe=0;
 Table(const Proposal& prop,int horizon,int size=200):grid(size),more(size+1),require(size+1){
  bad=128.*horizon*prop.harm;
  good=128.*horizon*prop.reportedGain;
  if(prop.share==0)return;
  double r=prop.f[prop.setting];
  vector<Row> mat(size+1);
  vector<double> v(size+1),safeV(size+1),up(size+1),safeUp(size+1);
  for(int j=0;j<=grid;j++){
   double p=double(j)/grid;
   // Joint count law is symmetric under exchange. Sum the upper triangle twice off diagonal.
   for(int a=0;a<=B;a++)for(int b=a;b<=B;b++){
    double old=q0(a)*probability(late(oldRate,a),b);
    double next=q0(a)*probability(late(r,a),b);
    double mass=old*(1-p)+next*p;
    double at=clamp(grid*next*p/mass,0.,double(grid));int k=min(grid-1,int(at));
    mat[j].weight.push_back((a==b?1.:2.)*mass);
    mat[j].lo.push_back(k);mat[j].frac.push_back(at-k);
   }
   assert(abs(accumulate(mat[j].weight.begin(),mat[j].weight.end(),0.)-1)<1.e-10);
   v[j]=min(good*p,bad*(1-p));
   safeV[j]=p>=20./21?v[j]:good*p;
  }
  for(int n=LIMIT-1;n>=0;n--){
   for(int j=0;j<=grid;j++){
    const auto &u=mat[j];double y=refFee,z=refFee,p=double(j)/grid;
    for(size_t i=0;i<u.lo.size();i++){
     int k=u.lo[i];double f=u.frac[i];
     y+=u.weight[i]*(v[k]+f*(v[k+1]-v[k]));
     z+=u.weight[i]*(safeV[k]+f*(safeV[k+1]-safeV[k]));
    }
    double stop=min(good*p,bad*(1-p));double restrictStop=p>=20./21?stop:good*p;
    more[j][n]=y<stop-1.e-11;
    require[j][n]=z<restrictStop-1.e-11;
    up[j]=min(y,stop);safeUp[j]=min(z,restrictStop);
   }
   v.swap(up);safeV.swap(safeUp);
  }
  expect=v[grid/2];expectSafe=safeV[grid/2];
  assert(expect<=min(good,bad)/2+1.e-6&&expectSafe<=good/2+1.e-6);
 }
 bool choose(const Sequence& s,int n,bool restrict=false)const{
  return (!restrict||s.ratio[n]>=20.)&&s.posterior[n]*good>(1.-s.posterior[n])*bad+1.e-11;
 }
 Decide action(const Sequence &s,bool certified=false)const{
  if(bad==0)return {0,false};
  int n=0;
  while(n<LIMIT){
   int j=clamp(int(s.posterior[n]*grid+.5),0,grid);
   bool again=certified?require[j][n]:more[j][n];
   if(!again)break;
   n++;
  }
  return {n,choose(s,n,certified)};
 }
 Decide threshold(const Sequence &s)const{
  if(bad==0)return {0,false};
  int n=0;
  while(n<LIMIT&&s.ratio[n]<20.&&s.ratio[n]>.05)n++;
  return {n,choose(s,n,true)};
 }
};
double loss(const Payoff& pay,Decide d,int h){return (d.accept?pay.newAction:pay.old)+refFee*d.n/(h*128.);}

