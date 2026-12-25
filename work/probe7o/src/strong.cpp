#include "live.hpp"
const double powers[]={0.,.125,.25,.5,1.,2.};
struct Total{
 double all=0,reads=0,n=0,alarms=0,peak=0,clarity=0,final=0;
 int last=0;
 void emit(ostream& f)const{
  f<<','<<all/E<<','<<reads/E<<','<<n/E<<','<<alarms<<','<<peak<<','<<clarity/E<<','<<final<<','<<last<<'\n';
 }
};
Total tryRule(const Tape& tape,string name,double power=0,double threshold=0,Calendar* log=nullptr,const Calendar* replay=nullptr){
 Total r;HMM m(-1);
 bool mask=name=="blind"||name=="optional",simple=name=="threshold";
 for(int e=0;e<E;e++){
  auto &v=tape.events[e];double p=m.mean;
  bool read=!mask||(name=="optional"&&.144*catalog.baseLoss*abs(p-.5)>.01);
  int y=read?v.y:0;
  bool a=read&&(1-2*p)*signal(y)>0;
  bool t=false;
  if(read){
   if(simple)t=abs(signal(y))*pow(max(0.,4*p*(1.-p)),power)>=threshold;
   else if(replay)t=(*replay)[e];
   else if(name=="always")t=true;
   else if(name=="schedule")t=policy[6].check(p,y);
   else t=policy[nearSpeed(m.speed)].check(p,y);
   r.last=e+1;
  }
  if(log)(*log)[e]=t;
  r.all+=.16*(a!=v.safeLater)+costs*(int(t)+int(read));
  r.reads+=read;r.n+=t;r.clarity+=t*abs(signal(y));
  r.alarms=max(r.alarms,double(!v.dangerB&&p>=.9));r.peak=max(r.peak,p);
  m.update(t?v.stamp:0.);
 }
 r.final=m.speed;
 return r;
}
Calendar permute(const Tape& tape,const Calendar& src,mt19937_64& g,int width){
 Calendar out=src;
 for(int t=0;t<E;t+=width){
  array<vector<int>,B+1> sets;
  for(int i=t;i<t+width;i++)sets[tape.events[i].y].push_back(i);
  for(auto &s:sets){
   int before=0,after=0;
   for(auto i:s)before+=src[i];
   for(int n=int(s.size());n>1;n--){int j=int(unit(g)*n);swap(out[s[n-1]],out[s[j]]);}
   for(auto i:s)after+=out[i];
   assert(before==after);
  }
 }
 return out;
}
int main(){
 for(auto h:hs)policy.emplace_back(h);
 auto val=output("strong_val","a,threshold,loss");
 auto raw=output("strong","rep,world,policy,loss,reads,checks,alarm,peak,clarity_sum,finalSpeed,last");
 auto grid=output("strong_grid","rep,world,original,fine,buy0,buy1");
 double score=1,best=0,cut=0;
 vector<Tape> sets;sets.reserve(96*4);
 for(int i=0;i<96;i++)for(int w=0;w<4;w++)sets.emplace_back(1775101,i,w);
 for(double power:powers)for(int k=1;k<=19;k++){
  double z=0;for(auto &t:sets)z+=tryRule(t,"threshold",power,k*.05).all/(sets.size()*E);
  val<<power<<','<<k*.05<<','<<z<<'\n';
  if(z<score){best=power;cut=k*.05;score=z;}
 }
 cout<<"threshold "<<best<<" "<<cut<<" "<<score<<endl;
 for(int w=0;w<8;w++)for(int i=0;i<512;i++){
  Tape t(1780101,i,w);Calendar src{};
  auto emit=[&](string name,Total a){raw<<i<<','<<cases[w]<<','<<name;a.emit(raw);};
  auto a=tryRule(t,"adapt",0,0,&src);emit("adapt",a);
  if(i<8)assert(abs(simulate(t,Plan{"adapt",'a'}).loss-a.all)<1.e-8);
  mt19937_64 rs(1781101+uint64_t(i)*123);
  for(int width:{128,E}){
   auto order=permute(t,src,rs,width);
   auto b=tryRule(t,"perm",0,0,nullptr,&order);
   assert(b.n==a.n&&abs(b.clarity-a.clarity)<1.e-8);
   emit(width==E?"shuffle":"block",b);
  }
  for(string name:{"always","schedule","blind","optional","threshold"})emit(name,tryRule(t,name,best,cut));
 }
 cout<<"original series complete"<<endl;
 vector<Solve> fine;for(auto h:hs)fine.emplace_back(h,1600);
 for(int i=0;i<32;i++)for(int w=0;w<4;w++){
  Tape t(1780101,i,w);auto a=tryRule(t,"adapt");fine.swap(policy);auto b=tryRule(t,"adapt");fine.swap(policy);
  grid<<i<<','<<cases[w]<<','<<a.all/E<<','<<b.all/E<<','<<a.n<<','<<b.n<<'\n';
 }
 cout<<"grid check complete"<<endl;
 return 0;
}
