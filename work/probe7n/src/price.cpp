#define main prior_main
#include "main.cpp"
#undef main
#include "lattice.hpp"
constexpr int trials=96;
const int hs[]={8,96};
const vector<int> ks={0,2,4,8,12,16,24,32,40,48};
const vector<string> price_names={"early","late","center","split","new"};
struct Machine{
 Vec trueF{};
 array<Episode,Nfit+trials> ep{};
 array<int,Nfit> rnd{};
 array<double,trials> price{};
 Machine(int seed,int w,int i){
  mt19937_64 gen(uint64_t(seed)*1000003+i),aux(uint64_t(seed)*3000017+i);
  if(w!=4)trueF=curve(w);
  else{
   int a=int(T*unit(aux)),b=int((T-1)*unit(aux));if(b>=a)b++;
   if(b<a)swap(a,b);
   double survive=.5*unit(aux),side=.1+.8*unit(aux);
   for(int t=0;t<T;t++)trueF[t]=(1-survive)*(t>=b?1.:(t>=a?side:0.));
  }
  for(auto& s:ep){
   double u=unit(gen);
   for(int j=0;j<T;j++){
    s.state[j]=(u<trueF[j]);s.y[j]=count8(gen,s.state[j]?safe:danger);
   }
  }
  for(auto& x:rnd)x=int(unit(aux)*T);
  for(auto& c:price)c=unit(aux)*D;
 }
};
struct Run{
 int n=0,firstskip=Nfit+1;
 double train=0,loss=0,old=0,mid=0,high=0,mse=0,integral=0,wrong=0,miss=0;
 int h=0;
 double all()const{return (train*Nfit+loss*h)/(Nfit+h);}
};
double actual(double c,bool z,double p){
 bool open=D*(1-p)<c-1e-12;
 return open?(!z)*(D-c):z*c;
}
void check_identity(const Moments &m,const Choice& q){
 // Numerical quadrature via trapezoids split at the action switch of each posterior.
 auto area=[](double p){
  double cut=D*(1-p);
  return (cost(p,0)+cost(p,cut))*cut*.5/D+cost(p,cut)*(D-cut)*.5/D;
 };
 for(int t=0;t<T;t++){
  double gain=0;
  for(int j=0;j<T;j++){
   double v=area(m.f[j]);gain+=v;
   for(int y=0;y<=B;y++){
    double b=obs.b[y],d=obs.a[y]-b;
    double py=b+d*m.f[t];
    gain-=py*area((b*m.f[j]+d*m.joint[t][j])/py);
   }
  }
  assert(abs(gain-q.variance[t]*D*.5)<1e-11);
 }
}
Run play_price(const Machine& mach,int h,string pol,int cap=Nfit,bool verify=false){
 Run r;r.h=h;Lattice l;
 bool need=pol=="across"||pol=="fixedprice"||pol=="variance";
 Moments m;bool done=false;
 for(int e=0;e<Nfit;e++){
  if(!done)m=l.calc(need&&e<cap);
  int t=-1;
  if(!done&&e<cap){
   if(pol=="cycle")t=e%T;
   else if(pol=="random")t=mach.rnd[e];
   else if(pol=="variance")t=pick(m,.08,0,false,true).ix;
   else if(pol=="immediate")t=pick(m,.08,0,false).ix;
   else if(pol=="option")t=pick(m,.08,0,true).ix;
   else if(pol=="fixedprice")t=pick(m,.08,h,true).ix;
   else if(pol=="across"){
    auto q=pick(m,.08,0,false,true);
    if(verify)check_identity(m,q);
    double best=fee/H;
    for(int j=0;j<T;j++){
     double value=q.now[j]+h*D*.5*q.variance[j];
     if(value>best+1e-12){best=value;t=j;}
    }
   }else assert(false);
  }
  auto& s=mach.ep[e];
  if(t>=0){r.n++;r.train+=fee/H;l.record(t,s.y[t]);}
  else{done=true;r.firstskip=min(r.firstskip,e+1);}
  for(int j=0;j<T;j++){
   double p=m.f[j];
   if(t>=0&&j>=t){
    int y=s.y[t];double d=obs.a[y]-obs.b[y];
    p=(obs.b[y]*p+d*m.f[t])/(obs.b[y]+d*m.f[t]);
   }
   r.train+=actual(.08,s.state[j],p);
  }
 }
 assert(r.n+1==r.firstskip);
 r.train/=Nfit*T;
 m=l.calc(false);
 for(int j=0;j<T;j++){
  double p=m.f[j],v=mach.trueF[j];
  r.mse+=pow(p-v,2)/T;
  // Excess over the clairvoyant-state oracle, averaged over price and state.
  r.integral+=D*.5*(v*pow(1-p,2)+(1-v)*p*p)/T;
  for(int e=0;e<h;e++){
   bool z=mach.ep[Nfit+e].state[j];
   double c=mach.price[e];bool release=D*(1-p)<c-1e-12;
   r.loss+=actual(c,z,p)/(T*h);r.wrong+=(!z&&release)/double(T*h);r.miss+=(z&&!release)/double(T*h);
   r.old+=actual(.08,z,p)/(T*h);r.mid+=actual(.16,z,p)/(T*h);r.high+=actual(.28,z,p)/(T*h);
  }
 }
 return r;
}
#ifndef STOP_STUDY
int main(){
 auto val=output("price_val","policy,horizon,k,cost,selected");
 auto test=output("price","policy,horizon,world,rep,checks,train,deployed,total,curve_mse,integral,wrong,miss,old,mid,high");
 for(int h:hs){
  int opt[2]={0,0};
  for(int b=0;b<2;b++){
   string name=b?"variance":"cycle";
   vector<double> score;
   for(int k:ks){
    double loss=0;
    for(int i=0;i<64;i++)for(int w=0;w<4;w++)
     loss+=play_price(Machine(1640101,w,i),h,name,k).all()/(64*4);
    score.push_back(loss);
   }
   opt[b]=ks[min_element(score.begin(),score.end())-score.begin()];
   for(size_t j=0;j<ks.size();j++)
    val<<name<<','<<h<<','<<ks[j]<<','<<score[j]<<','<<(ks[j]==opt[b])<<'\n';
   val.flush();cout<<"selected "<<h<<" "<<name<<" "<<opt[b]<<endl;
  }
  for(string pol:{"across","option","fixedprice","none","immediate","variance","cycle","random","cap_cycle","cap_var"}){
   for(int w=0;w<5;w++)for(int i=0;i<384;i++){
    string sub=pol=="cap_cycle"?"cycle":(pol=="cap_var"?"variance":pol);
    int cap=pol=="cap_cycle"?opt[0]:(pol=="cap_var"?opt[1]:(pol=="none"?0:Nfit));
    auto r=play_price(Machine(1641101,w,i),h,sub,cap,i<3);
    test<<pol<<','<<h<<','<<price_names[w]<<','<<i<<','<<r.n<<','<<r.train<<','<<r.loss<<','<<r.all()
      <<','<<r.mse<<','<<r.integral<<','<<r.wrong<<','<<r.miss<<','<<r.old<<','<<r.mid<<','<<r.high<<'\n';
   }
   test.flush();cout<<h<<" done "<<pol<<endl;
  }
 }
 return 0;
}
#endif
