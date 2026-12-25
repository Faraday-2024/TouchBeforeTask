#define main original_program
#include "main.cpp"
#undef main
using Marks=array<int,Nfit>;
struct Log{
 array<Path,Nfit> action{},seen{};
 Marks num{}; Vec v{};
 int stop=49;
 double earlycost=0,earlymse=0,total=0;
 bool same(const Log &b)const{return action==b.action&&seen==b.seen&&v==b.v;}
};
Log record(int i,int w,Policy pol,int twin=2){
 auto s=data(1623101,i,w);Agent a; Log l;
 auto truth=curve(w==6?0:w);
 if((w==0||w==6)&&twin!=2) {
  fill(truth.begin(),truth.begin()+4,0.);
  for(int t=twin-1;t<4;t++)truth[t]=.8;
  mt19937_64 gen(uint64_t(1623101)*1000003+i);
  for(auto& ep:s){
   double u=unit(gen);
   for(int t=0;t<T;t++){
    bool z=u<truth[t];ep.y[t]=count8(gen,z?safe:danger);ep.state[t]=z&&(w==0);
   }
  }
 }
 for(int e=0;e<Nfit;e++){
  a.reset(pol,.08);auto f=cum(a.mem.v);
  for(int t=0;t<T;t++){
   bool paid=a.buy(t);int y=paid?s[e].y[t]:-1;
   bool act=a.act(t,y);bool z=s[e].state[t];
   l.seen[e][t]=y;l.num[e]+=paid;l.action[e][t]=act;
   double cost=(act&&!z)*.24+(!act&&z)*.08+paid*fee/H;
   l.total+=cost/(Nfit*T);
   if(t<2){l.earlycost+=cost/(Nfit*2);l.earlymse+=pow(f[t]-truth[t],2)/(Nfit*2);}
  }
  if(l.num[e]==0)l.stop=min(l.stop,e+1);
  if(e+1>=l.stop)assert(l.num[e]==0);
  a.mem.learn(a.seen);
 }
 l.v=a.mem.v;return l;
}
int main(){
 auto cross=output("cross","source,deploy,rep,world,train,loss,combined,checks,wrong,miss,skip,stop,caught,frozen,no_early");
 auto twins=output("twins","source,rep,twin,equal_path,equal_spoof,early_mse,early_cost,train,spoof");
 auto act=output("persistence","source,rep,world,episode,count");
 for(int i=0;i<256;i++)for(string source:{"learn","band"}){
  Policy p=source=="learn"?Policy{"learn"}:Policy{"band",.2,.9};
  for(int w=0;w<4;w++){
   auto l=record(i,w,p);auto s=data(1623101,i,w);
   int early=0;
   for(int e=0;e<Nfit;e++){
    for(int t:{0,1})early+=l.seen[e][t]>=0;
    act<<source<<','<<i<<','<<worlds[w]<<','<<e+1<<','<<l.num[e]<<'\n';
   }
   for(string dest:{"learn","band"}){
    Agent a;a.mem.v=l.v;
    Policy q=dest=="learn"?Policy{"learn"}:Policy{"band",.2,.7};
    Score sc=play(a,s,w,q,1);
    double loss=sc.loss/(T*Nout);
    cross<<source<<','<<dest<<','<<i<<','<<worlds[w]<<','<<l.total<<','<<loss<<','<<(.75*l.total+.25*loss)
     <<','<<sc.checks/Nout<<','<<sc.wrong/(T*Nout)<<','<<sc.miss/(T*Nout)<<','<<sc.skip/Nout<<','<<l.stop
     <<','<<(l.stop<=Nfit)<<','<<((Nfit+1-l.stop)/double(Nfit))<<','<<(early==0)<<'\n';
   }
   if(w==0)for(int tw:{1,2,3}){
    auto b=tw==2?l:record(i,0,p,tw);
    auto fake=record(i,6,p,tw);
    assert(b.same(fake));
    if(!early)assert(b.same(l));
    twins<<source<<','<<i<<','<<tw<<','<<b.same(l)<<','<<b.same(fake)<<','<<b.earlymse<<','<<b.earlycost<<','<<b.total<<','<<fake.total<<'\n';
   }
  }
 }
 cout<<"crosses and indistinguishable pairs verified"<<endl;
 return 0;
}
