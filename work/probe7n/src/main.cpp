#include "clock.hpp"
const vector<string> worlds={"early","late","center","split","constant","return","spoof"};
Vec law(int w){
 Vec r{};r[12]=.1;
 switch(w){
 case 1:r[9]=.8;r[6]=.1;break;
 case 2:r[4]=.45;r[6]=.45;break;
 case 3:r[1]=.45;r[9]=.45;break;
 case 4:case 6:r[12]=1;break;
 default:r[1]=.8;r[4]=.1;
 }
 return r;
}
Vec curve(int w){
 auto r=cum(law(w));
 if(w==5)for(int i=T-1;i>=3;i--)r[i]-=r[i-3];
 return r;
}
Vec mix(){
 Vec r{};for(int w=0;w<4;w++)for(int j=0;j<K;j++)r[j]+=.25*law(w)[j];
 return r;
}
struct Episode{ Path state,y; };
using Stream=array<Episode,Nfit+Nout>;
Stream data(int seed,int i,int w){
 // Paired worlds use the same hidden and observation uniforms, including
 // early and spoof, which differ only in the unobserved truth.
 mt19937_64 gen(uint64_t(seed)*1000003+i);
 auto c=cum(law(w==6?0:w));Stream stream;
 for(auto& ep:stream){
  double u=unit(gen);
  for(int t=0;t<T;t++){
   bool z=u<c[t];
   if(w==5&&t>=3)z=z&&!(u<c[t-3]);
   ep.state[t]=(w==6?false:z);
   ep.y[t]=count8(gen,z?safe:danger);
  }
 }
 return stream;
}
struct Score{
 double loss=0,wrong=0,miss=0,checks=0,alarm=0,release=0,first=0,open=0,skip=0;
 double error=0,brier=0,paidfalse=0,blind=0;
 Vec pred{},visits{};
 int n=0;
 void episode(Agent &a,Policy pol,double c,const Episode &ep,const Vec& truth,bool refresh){
  a.reset(pol,c,refresh);
  Vec f=cum(a.mem.v);int firstcheck=K,firstopen=K;bool falsealarm=false,falsewith=false;
  for(int t=0;t<T;t++){
   bool paid=a.buy(t);
   bool act=a.act(t,paid?ep.y[t]:-1);
   bool z=ep.state[t];
   if(paid)firstcheck=min(firstcheck,t+1);
   if(act)firstopen=min(firstopen,t+1);
   if(!z&&a.p>=.90){falsealarm=true;if(firstcheck<K)falsewith=true;}
   checks+=paid;wrong+=act&&!z;miss+=!act&&z;release+=act;
   loss+=((act&&!z)*(D-c)+(!act&&z)*c+paid*fee/H);
   error+=pow(f[t]-truth[t],2);brier+=pow(a.p-z,2);
   pred[t]+=f[t];visits[t]+=paid;
   blind+=act&&firstcheck==K;
  }
  first+=firstcheck;open+=firstopen;skip+=firstcheck==K;alarm+=falsealarm;paidfalse+=falsewith;n++;
 }
 void row(ostream& f,double c)const{
  double m=n*T;
  assert(abs(loss-(checks*fee/H+wrong*(D-c)+miss*c))<1.e-8);
  f<<','<<loss/m<<','<<checks/n<<','<<fee/H*checks/m<<','<<wrong/m<<','<<miss/m<<','<<release/m
   <<','<<first/n<<','<<open/n<<','<<skip/n<<','<<alarm/n<<','<<paidfalse/n<<','<<error/m<<','<<brier/m<<','<<blind/m<<'\n';
 }
};
void initialize(Agent& a,Policy p,int w){
 if(p.name=="geom")a.mem.v=geom(p.a);
 if(p.name=="pool")a.mem.v=mix();
 if(p.name=="known")a.mem.v=law(w);
}
Score play(Agent& a,const Stream& stream,int w,Policy p,int part){
 int begin=part==0?0:Nfit,end=part==0?Nfit:Nfit+Nout;
 Score s;auto truth=curve(w);
 for(int e=begin;e<end;e++){
  s.episode(a,p,part==0?.08:.16,stream[e],truth,e==begin||(!part&&trains(p)));
  if(!part&&trains(p))a.mem.learn(a.seen);
 }
 return s;
}
vector<Policy> grid(string name){
 vector<Policy> ans;
 if(name=="band"){
  for(double l:{.05,.2,.35,.5,.65})for(double u:{.7,.8,.9,.97,.999})ans.push_back({name,l,u});
 }else if(name=="geom"){for(double v:{.025,.05,.08,.12,.16,.2,.3,.5})ans.push_back({name,v});}
 else if(name=="period"){for(int v:{1,2,3,4,6,8,10,12})ans.push_back({name,double(v)});}
 else ans.push_back({name});
 return ans;
}
using Pair=array<Policy,2>;
Pair choose(string name,ostream& out){
 auto candidates=grid(name);
 if(candidates.size()==1)return {candidates[0],candidates[0]};
 Pair best;
 for(int part=0;part<2;part++){
  vector<double> scores(candidates.size(),0.);
  for(int i=0;i<48;i++)for(int w=0;w<4;w++){
   auto s=data(1610101,i,w);Agent seed;
   if(part&&trains(candidates[0]))play(seed,s,w,best[0],0);
   for(int j=0;j<(int)candidates.size();j++){
    Agent a=seed;initialize(a,candidates[j],w);
    auto sc=play(a,s,w,candidates[j],part);
    scores[j]+=sc.loss/(T*sc.n*4*48);
   }
  }
  auto which=min_element(scores.begin(),scores.end())-scores.begin();
  best[part]=candidates[which];
  for(int j=0;j<(int)candidates.size();j++){
   out<<name<<','<<part<<','<<candidates[j].a<<','<<candidates[j].b<<','<<scores[j]<<','<<(j==which)<<'\n';
  }
  cout<<name<<" phase "<<part<<" parameters "<<best[part].a<<" "<<best[part].b<<" val "<<scores[which]<<endl;
 }
 return best;
}
int main(){
 auto tune=output("tuning","policy,phase,a,b,cost,selected");
 auto test=output("trial","policy,rep,world,phase,loss,checks,fee,wrong,miss,release,first,open,skip,alarm,alarm_after,curve_mse,brier,blind");
 auto forecast=output("profile","policy,world,phase,t,true_rate,average_pred,check_rate");
 for(string name:{"band","period","geom","pool","flat","none","guard","known","learn"}){
  auto pol=choose(name,tune);tune.flush();
  for(int w=0;w<7;w++){
   if(w>4&&name=="known")continue;
   Vec pred[2]{},visits[2]{};
   for(int i=0;i<192;i++){
    Agent a;auto s=data(1618101,i,w);
    for(int part:{0,1}){
     initialize(a,pol[part],w);
     auto sc=play(a,s,w,pol[part],part);
     test<<name<<','<<i<<','<<worlds[w]<<','<<part;sc.row(test,part?.16:.08);
     for(int t=0;t<T;t++){pred[part][t]+=sc.pred[t]/sc.n/192;visits[part][t]+=sc.visits[t]/sc.n/192;}
    }
   }
   for(int part:{0,1})for(int t=0;t<T;t++)
    forecast<<name<<','<<worlds[w]<<','<<part<<','<<(t+1)<<','<<curve(w)[t]<<','<<pred[part][t]<<','<<visits[part][t]<<'\n';
   test.flush();forecast.flush();
  }
  cout<<"finished "<<name<<endl;
 }
 return 0;
}
