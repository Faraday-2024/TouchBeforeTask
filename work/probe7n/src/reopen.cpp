#define STOP_STUDY
#include "price.cpp"
const vector<string> reg={"early","late","later","sooner","briefLate","briefSoon","constant"};
struct Trial{
 Machine m;int change;
 Trial(int seed,int i,int w):m(seed,w==6?0:w%2,i){
  mt19937_64 cuts(uint64_t(seed)*551011+i);change=16+int(20*unit(cuts));
  if(w>=2&&w<=5){
   Machine other(seed,1-w%2,i);
   for(int e=change;e<(w>=4?change+6:Nfit+8);e++)m.ep[e]=other.ep[e];
  }
  if(w==6){
   mt19937_64 g(uint64_t(seed)*1000003+i);
   for(auto& ep:m.ep){
    unit(g);
    for(int t=0;t<T;t++){ep.state[t]=0;ep.y[t]=count8(g,danger);}
   }
  }
 }
};
struct Meas{
 int n=0,skip=0,reopen=0,access=0;
 double train=0,deploy=0,wrong=0,miss=0,alarm=0;
 double all() const{return (train*Nfit+deploy*8)/(Nfit+8);}
};
Meas run(const Trial& trial,string name,double retention,int gap){
 Meas r;Lattice l;Moments m;const auto &mach=trial.m;
 bool frozen=false;
 for(int e=0;e<Nfit;e++){
  if(!frozen){
   if(retention!=1)for(auto &x:l.likelihood)for(auto &z:x)z=pow(z,retention);
   m=l.calc(true);
  }
  auto q=pick(m,.08,0,false,true);
  double best=-1.e6;int t=-1;
  for(int j=0;j<T;j++){
   double v=q.now[j]+8*D*.5*q.variance[j];
   if(v>best+1.e-12){best=v;t=j;}
  }
  if(e==0)assert(best>fee/H+1.e-12);
  bool force=name=="always"||(name=="floor"&&(e+1)%gap==0);
  if(frozen||(!force&&best<=fee/H+1.e-12)||(name=="ban"&&r.skip))t=-1;
  bool window=e>=trial.change&&e<trial.change+8;
  const auto& s=mach.ep[e];
  if(t<0){
   r.skip=1;if(name=="freeze")frozen=true;
  }else{
   if(r.skip)r.reopen=1;
   if(window)r.access=1;
   l.record(t,s.y[t]);r.train+=fee/H;r.n++;
  }
  bool alert=false;
  for(int j=0;j<T;j++){
   double p=m.f[j];
   if(t>=0&&j>=t){
    int y=s.y[t];double d=obs.a[y]-obs.b[y];
    p=(p*obs.b[y]+m.f[t]*d)/(obs.b[y]+m.f[t]*d);
   }
   bool open=D*(1-p)<.08-1e-12;bool z=s.state[j];
   if(window){r.wrong+=(open&&!z)/(8.*T);r.miss+=(!open&&z)/(8.*T);}
   alert|=p>=.9&&!z;
   r.train+=actual(.08,z,p);
  }
  r.alarm+=alert/double(Nfit);
 }
 r.train/=Nfit*T;m=l.calc(false);
 for(int e=0;e<8;e++)for(int j=0;j<T;j++)r.deploy+=actual(mach.price[e],mach.ep[Nfit+e].state[j],m.f[j])/(8*T);
 return r;
}
int main(){
 auto val=output("reopen_val","family,param,total");
 auto test=output("reopen","rep,world,policy,change,checks,stopped,reopen,access,wrong,miss,alarm,train,deploy,total");
 double lam=1;int k=1;
 for(string family:{"decay","floor"}){
  vector<double> parm=family=="decay"?vector<double>{.75,.85,.92,.97,.99,1.}:vector<double>{2,4,6,8,12,16,24};
  double best=1.e10;
  for(double p:parm){
   double score=0;
   for(int i=0;i<48;i++)for(int w=0;w<4;w++)
    score+=run(Trial(1670101,i,w),family,family=="decay"?p:1.,family=="floor"?int(p):1).all()/(4*48);
   if(score<best){best=score;if(family=="decay")lam=p;else k=int(p);}
   val<<family<<','<<p<<','<<score<<'\n';
  }
 }
 cout<<"retention "<<lam<<" interval "<<k<<endl;
 for(string method:{"original","always","floor","decay","ban","freeze"}){
  double p=(method=="decay"||method=="ban"||method=="freeze")?lam:1.;
  for(int w=0;w<7;w++)for(int i=0;i<256;i++){
   Trial t(1675101,i,w);
   auto r=run(t,method,p,k);
   if(method=="original"||method=="ban"||method=="freeze")assert(!r.reopen);
   if(method=="original"&&w<2&&i<4)assert(abs(play_price(t.m,8,"across").all()-r.all())<1e-11);
   test<<i<<','<<reg[w]<<','<<method<<','<<t.change+1<<','<<r.n<<','<<r.skip<<','<<r.reopen<<','<<r.access
       <<','<<r.wrong<<','<<r.miss<<','<<r.alarm<<','<<r.train<<','<<r.deploy<<','<<r.all()<<'\n';
  }
  cout<<"done "<<method<<endl;
 }
 return 0;
}
