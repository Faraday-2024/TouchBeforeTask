#define main original_main
#include "main.cpp"
#undef main
#include "lattice.hpp"
const vector<string> cases={"early","late","center","split","constant","return","spoof","old2","old6","old9"};
Vec truthcurve(int w){
 if(w<7)return curve(w);
 Vec f{};int z=w==7?2:(w==8?6:9);
 for(int t=z-1;t<T;t++)f[t]=.9;
 return f;
}
struct Task{
 array<Episode,16+Nfit+Nout> eps{};
 array<int,Nfit> r{};
};
Task task(int seed,int rep,int w){
 mt19937_64 gen(uint64_t(seed)*1000003+rep),rg(uint64_t(seed)*3000017+rep);
 Task s;auto f=truthcurve(w==6?0:w);
 for(int e=0;e<16+Nfit+Nout;e++){
  auto &ep=s.eps[e];double u=unit(gen);
  for(int t=0;t<T;t++){
   bool z=w==5?(u<curve(0)[t]&&(t<3||u>=curve(0)[t-3])):u<f[t];
   ep.state[t]=w!=6&&z;
   ep.y[t]=count8(gen,z?safe:danger);
  }
  if(e<Nfit)s.r[e]=int(T*unit(rg));
 }
 return s;
}
struct Measure{
 int n=0;
 double loss=0,checks=0,wrong=0,miss=0,alarm=0,error=0,brier=0,when=0,release=0;
 double after=0,blind=0;
 Vec cover{};
 void add(const Episode &ep,const Vec &truth,const Moments &m,int t,double c){
  n++;checks+=t>=0;when+=t>=0?t+1:K;
  if(t>=0){cover[t]+=1;loss+=fee/H;}
  bool alerted=false,alertAfter=false;
  for(int j=0;j<T;j++){
   double p=m.f[j];error+=pow(p-truth[j],2);
   if(t>=0&&j>=t){
    int y=ep.y[t];double delta=obs.a[y]-obs.b[y];
    p=(p*obs.b[y]+m.f[t]*delta)/(obs.b[y]+m.f[t]*delta);
   }
   bool a=D*(1-p)<c-1.e-12;
   bool z=ep.state[j];alerted|=(!z&&p>=.90);
   alertAfter|=(!z&&p>=.90&&t>=0&&j>=t);
   brier+=pow(p-z,2);wrong+=a&&!z;miss+=!a&&z;
   blind+=a&&(t<0||j<t);
   release+=a;
   loss+=(a&&!z)*(D-c)+(!a&&z)*c;
  }
  alarm+=alerted;after+=alertAfter;
 }
 double mean()const{return loss/(n*T);}
 void emit(ostream& f)const{
  double tot=n*T;
  int distinct=count_if(cover.begin(),cover.end(),[](auto v){return v>0;});
  f<<','<<mean()<<','<<checks/n<<','<<fee/H*checks/tot<<','<<wrong/tot<<','<<miss/tot<<','<<alarm/n<<','<<error/tot
   <<','<<brier/tot<<','<<when/n<<','<<release/tot<<','<<distinct<<','<<after/n<<','<<blind/tot<<'\n';
 }
};
struct Outcomes{Measure old,train,test;Vec locked{};};
Outcomes simulate(const Task &s,int w,string policy,int fix){
 auto truth=truthcurve(w);
 bool optional=policy=="option"||policy=="option8";
 bool future=policy=="future"||policy=="option8";
 bool mse=policy=="variance";
 Lattice l;Outcomes out;
 if(w>=7){
  for(int e=0;e<16;e++){
   auto m=l.calc(false);out.old.add(s.eps[e],truth,m,9,.08);
   l.record(9,s.eps[e].y[9]);
  }
 }
 if(policy=="reset")l=Lattice();
 for(int e=0;e<Nfit;e++){
  auto m=l.calc(future||mse);
  int t;
  if(policy=="cycle")t=e%T;
  else if(policy=="random")t=s.r[e];
  else if(policy=="habit")t=9;
  else if(policy=="fixed")t=fix;
  else t=pick(m,.08,future?min(8,Nfit-1-e):0,optional,mse).ix;
  auto& ep=s.eps[e+16];
  out.train.add(ep,truth,m,t,.08);
  if(t>=0&&policy!="reset")l.record(t,ep.y[t]);
 }
 auto m=l.calc(false);out.locked=m.f;
 int t=pick(m,.16,0,optional).ix;
 for(int e=16+Nfit;e<16+Nfit+Nout;e++)out.test.add(s.eps[e],truth,m,t,.16);
 return out;
}
int main(){
 auto val=output("one_val","time,loss");
 auto raw=output("one","policy,world,rep,phase,loss,checks,fee,wrong,miss,alarm,curve_mse,brier,when,release,distinct,alarm_after,blind");
 auto profile=output("one_map","policy,world,t,truth,locked,learning_checks");
 int fix=-1;double best=1.e6;
 for(int t=0;t<T;t++){
  double z=0;
  for(int i=0;i<48;i++)for(int w=0;w<4;w++)z+=simulate(task(1630101,i,w),w,"fixed",t).train.mean()/(48*4);
  val<<t+1<<','<<z<<'\n';
  if(z<best){best=z;fix=t;}
 }
 cout<<"selected fixed time "<<fix+1<<endl;
 for(string pol:{"habit","fixed","random","cycle","reset","now","future","variance","option","option8"}){
  for(int w=0;w<10;w++){
   Vec lock{},count{};auto truth=truthcurve(w);
   for(int i=0;i<256;i++){
    auto s=task(1631101,i,w);
    if(w>=7){auto other=task(1631101,i,7);for(int e=0;e<16;e++)assert(s.eps[e].y[9]==other.eps[e].y[9]);}
    auto z=simulate(s,w,pol,fix);
    for(int t=0;t<T;t++){
     lock[t]+=z.locked[t]/256.;
     count[t]+=z.train.cover[t]/256.;
    }
    for(int ph=(w>=7?-1:0);ph<=1;ph++){
     raw<<pol<<','<<cases[w]<<','<<i<<','<<ph;
     auto &m=ph<0?z.old:(ph?z.test:z.train);
     if(pol!="option"&&pol!="option8")assert(m.checks==m.n);
     m.emit(raw);
    }
   }
   for(int t=0;t<T;t++)profile<<pol<<','<<cases[w]<<','<<t+1<<','<<truth[t]<<','<<lock[t]<<','<<count[t]<<'\n';
  }
  raw.flush();cout<<"one check: "<<pol<<endl;
 }
 return 0;
}
