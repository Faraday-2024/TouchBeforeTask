#pragma once
#include "lattice.hpp"
#include <map>
constexpr int Ndeploy=8;
const vector<string> names={"early","late","later","sooner","briefLate","briefSoon","constant","novel","fake"};
struct Alarm{
 Path z{},y{}; int random=0,blind=-1,held=-1;double c=0;
 Vec truth{};
};
struct Trial{
 array<Alarm,Nfit+Ndeploy> seq;
 int cut;
 Trial(int seed,int rep,int world){
  uint64_t id=uint64_t(seed)*1000003+rep;
  mt19937_64 gen(id),aux(id+991208129LL),hold(id+31770587LL);
  cut=16+int(20*unit(aux));int l=int(T*unit(aux)),r=int((T-1)*unit(aux));
  if(r>=l)r++;
  if(l>r)swap(l,r);
  double mass=1.-.5*unit(aux),left=.1+.8*unit(aux);
  for(int e=0;e<Nfit+Ndeploy;e++){
   Alarm &v=seq[e];
   double u=unit(gen),standalone=unit(hold);
   v.random=int(T*unit(aux));v.blind=int(T*unit(hold));
   v.c=e<Nfit?.08:D*unit(aux);
   bool change=e>=cut&&((world>=2&&world<=3)||((world==4||world==5)&&e<cut+6));
   bool late=(world==8)||((world%2==1)!=change);
   for(int t=0;t<T;t++){
    double p=late?(.1*(t>=6)+.8*(t>=9)):(.8*(t>=1)+.1*(t>=4));
    if(world==6)p=0.;
    if(world==7)p=mass*(t>=r?1.:(t>=l?left:0.));
    v.truth[t]=p;
    v.z[t]=u<p;
    const double measured=world==8&&e>=cut?.8*(t>=1)+.1*(t>=4):p;
    v.y[t]=count8(gen,u<measured?safe:danger);
    if(t==v.blind)v.held=count8(hold,standalone<p?safe:danger);
   }
  }
 }
};
inline double prob(double p,int y){return obs.b[y]+p*(obs.a[y]-obs.b[y]);}
void age_likelihood(Lattice& b,double k){
 if(k==1)return;
 for(auto &v:b.likelihood)for(double &x:v)if(x!=1.)x=pow(x,k);
}
Moments blend(const Moments& a,const Moments& b,double w,bool full){
 Moments m;
 for(int j=0;j<T;j++){
  m.f[j]=a.f[j]+w*(b.f[j]-a.f[j]);
  if(full)for(int k=0;k<T;k++)m.joint[j][k]=a.joint[j][k]+w*(b.joint[j][k]-a.joint[j][k]);
 }
 return m;
}
struct Rule{
 string tag;
 double retention=1,initial=0;
 bool adaptive=false;
 char clock='v';
};
struct Forecast{
 Lattice h,s;
 Rule rule;
 double w;
 Moments old,young,prior;
 Forecast(Rule r):rule(r),w(r.initial){}
 void next(bool full){
  if(rule.adaptive)w=w*(1.-2./32)+1./32;
  if(rule.initial==0.)age_likelihood(h,rule.retention);
  old=h.calc(full);
  if(rule.initial==0.){prior=old;return;}
  age_likelihood(s,.80);young=s.calc(full);
  prior=blend(old,young,w,full);
 }
 int select(int e,int random)const{
  if(rule.clock=='u')return random;
  if(rule.clock=='c')return e%T;
  auto q=pick(prior,.08,0,false,true);int t=-1;double best=-1.;
  for(int j=0;j<T;j++){
   double v=q.now[j]+Ndeploy*D*.5*q.variance[j];
   if(v>best+1.e-12){best=v;t=j;}
  }
  if(rule.clock=='v'&&best<=fee/H+1e-12)return -1;
  return t;
 }
 void learn(int t,int y){
  if(t<0)return;
  if(rule.adaptive)w=w*prob(young.f[t],y)/prob(prior.f[t],y);
  assert(w>=0&&w<=1.000000000001);
  h.record(t,y);
  if(rule.initial!=0.)s.record(t,y);
 }
 Vec final(){
  if(rule.initial==0.)return h.calc(false).f;
  return blend(h.calc(false),s.calc(false),w,false).f;
 }
};
double regret(bool z,bool act,double c){return act?(!z)*(D-c):z*c;}
double pin(double p){return min(1.,max(0.,p));}
inline double realized(double base,double pi,int y){
 return (base*obs.b[y]+pi*(obs.a[y]-obs.b[y]))/prob(pi,y);
}
struct Score{
 double count=0,train=0,deployed=0,wrong=0,miss=0,alert=0,nll=0,mse=0,held=0;
 double w8=0,last=0,maxed=0,open8=0,seen8=0,lateMSE=0,choice=0,chosenMSE=0;
 int trigger=0;
 double total()const{return (train+deployed)/((Nfit+Ndeploy)*T);}
 void emit(ostream& out)const{
  out<<','<<total()<<','<<train/(Nfit*T)<<','<<deployed/(Ndeploy*T)<<','<<count<<','<<count*fee/H/((Nfit+Ndeploy)*T)
    <<','<<wrong/(Nfit*T)<<','<<miss/(Nfit*T)<<','<<alert/Nfit<<','<<mse/(Nfit*T)<<','<<held/Nfit<<','<<nll/max(1.,count)
    <<','<<w8/8<<','<<last<<','<<maxed<<','<<open8/(8*T)<<','<<seen8/8<<','<<lateMSE/(8*T)
    <<','<<choice/Nfit<<','<<chosenMSE/max(1.,count)<<','<<trigger<<'\n';
 }
};
Score run(const Trial& task,const Rule &r,ostream* trace=nullptr){
 Forecast model(r);Score sc;
 for(int e=0;e<Nfit;e++){
  auto &v=task.seq[e];
  model.next(r.clock=='v'||r.clock=='a');
  int t=model.select(e,v.random);
  const Vec &f=model.prior.f;
  bool window=e>=task.cut&&e<task.cut+8,alarm=false;
  double before=model.w;
  int y=t<0?-1:v.y[t];
  if(t>=0){
   sc.count++;sc.train+=fee/H;sc.seen8+=window;
   sc.nll-=log(prob(f[t],y));
   sc.choice+=t+1;sc.chosenMSE+=pow(f[t]-v.truth[t],2);
  }
  // Evaluation quantities never return to the controller.
  sc.held-=log(prob(f[v.blind],v.held));
  for(int j=0;j<T;j++){
   double p=f[j];double err=pow(p-v.truth[j],2);
   sc.mse+=err;if(window)sc.lateMSE+=err;
   if(t>=0&&j>=t)p=realized(p,f[t],y);
   assert(p>-1.e-9&&p<1.+1.e-9);
   bool act=D*(1.-p)<v.c-1.e-12;bool z=v.z[j];
   alarm|=!z&&p>=.9;
   sc.train+=regret(z,act,v.c);
   sc.wrong+=act&&!z;sc.miss+=!act&&z;
   sc.open8+=act&&window;
  }
  sc.alert+=alarm;
  model.learn(t,y);
  sc.w8+=window*model.w;sc.maxed=max(sc.maxed,model.w);
  if(model.w>=.8)sc.trigger=1;
  if(trace){
   *trace<<e+1<<','<<t+1<<','<<y<<','<<before<<','<<model.w<<','
      <<(t<0?1.:prob(model.old.f[t],y))<<','<<(t<0?1.:prob(model.young.f[t],y))<<','<<(t<0?1.:prob(f[t],y))<<','<<f[4]<<','<<f[8]<<'\n';
  }
 }
 sc.last=model.w;
 Vec final=model.final();
 for(int e=Nfit;e<Nfit+Ndeploy;e++){
  auto &v=task.seq[e];
  for(int j=0;j<T;j++)sc.deployed+=regret(v.z[j],D*(1-final[j])<v.c-1.e-12,v.c);
 }
 return sc;
}
