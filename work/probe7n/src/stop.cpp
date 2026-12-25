#define STOP_STUDY
#include "price.cpp"
using Curve=array<Run,Nfit+1>;
struct Cut{
 Curve at{};int mine=Nfit;
 explicit Cut(int seed,int i,int w,int h){
  int last=w==5?1:(w==6?0:w);
  Machine m(seed,last,i);
  if(w>=5){Machine start(seed,1-last,i);copy_n(start.ep.begin(),Nfit/2,m.ep.begin());}
  Lattice l;double past=0;
  int left[T]={};
  for(int e=0;e<Nfit;e++)for(int j=0;j<T;j++)left[j]+=m.ep[e].state[j];
  for(int k=0;k<=Nfit;k++){
   auto mom=l.calc(k<Nfit);
   Run &r=at[k];r.h=h;r.n=k;
   double train=past;
   for(int t=0;t<T;t++){
    double p=mom.f[t],f=m.trueF[t];
    train+=left[t]*actual(.08,true,p)+(Nfit-k-left[t])*actual(.08,false,p);
    r.mse+=pow(p-f,2)/T;
    r.integral+=D*.5*(f*pow(1-p,2)+(1-f)*p*p)/T;
    for(int e=0;e<h;e++)r.loss+=actual(m.price[e],m.ep[Nfit+e].state[t],p)/(T*h);
   }
   r.train=train/(T*Nfit);
   if(k==Nfit)break;
   auto q=pick(mom,.08,0,false,true);
   int t=-1;double best=-1.e6;
   for(int j=0;j<T;j++){
    double val=q.now[j]+h*D*.5*q.variance[j];
    if(val>best+1e-12){best=val;t=j;}
   }
   if(best<=fee/H+1e-12)mine=min(mine,k);
   auto &s=m.ep[k];past+=fee/H;
   for(int j=0;j<T;j++){
    double p=mom.f[j];left[j]-=s.state[j];
    if(j>=t){
     int y=s.y[t];double d=obs.a[y]-obs.b[y];
     p=(obs.b[y]*p+d*mom.f[t])/(obs.b[y]+d*mom.f[t]);
    }
    past+=actual(.08,s.state[j],p);
   }
   l.record(t,s.y[t]);
  }
  if(i<3&&w<5){
    Run ref=play_price(m,h,"across");
    assert(ref.n==mine&&abs(at[mine].all()-ref.all())<1.e-11);
  }
 }
};
int main(){
 auto validation=output("stop_val","horizon,k,total,selected");
 auto test=output("stop","horizon,rep,world,policy,checks,train,deploy,total,integrated,curve_mse,still");
 vector<string> labels=price_names;labels.push_back("later");labels.push_back("sooner");
 for(int h:hs){
  array<double,Nfit+1> scores{};
  for(int i=0;i<96;i++)for(int w=0;w<4;w++){
   Cut z(1650101,i,w,h);
   for(int k=0;k<=Nfit;k++)scores[k]+=z.at[k].all()/(96*4);
  }
  int opt=min_element(scores.begin(),scores.end())-scores.begin();
  for(int k=0;k<=Nfit;k++)validation<<h<<','<<k<<','<<scores[k]<<','<<(k==opt)<<'\n';
  cout<<h<<" best fixed k "<<opt<<endl;
  for(int pair=0;pair<256;pair++){
   vector<Cut>a;
   for(int j=0;j<2;j++)for(int w=0;w<7;w++)a.emplace_back(1656101,pair*2+j,w,h);
   for(int j=0;j<2;j++)for(int w=0;w<7;w++){
    int idx=j*7+w;auto &x=a[idx];
    auto emit=[&](string label,int n){
     auto &r=x.at[n];
     test<<h<<','<<pair*2+j<<','<<labels[w]<<','<<label<<','<<n<<','<<r.train<<','<<r.loss<<','<<r.all()
         <<','<<(r.train*Nfit+r.integral*h)/(Nfit+h)<<','<<r.mse<<','<<(n>24)<<'\n';
    };
    emit("self",x.mine);emit("all",Nfit);emit("fixed",opt);emit("within",a[(1-j)*7+w].mine);
    if(w<4)emit("swap",a[j*7+((w+1)%4)].mine);
   }
   if(pair%64==63)cout<<h<<" pairs "<<pair+1<<endl;
  }
  test.flush();
 }
 return 0;
}
