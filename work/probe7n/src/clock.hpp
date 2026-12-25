// 07N. No access to hidden states or scores inside Memory, DP, Agent.
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <utility>
using namespace std;
constexpr int T=12,K=T+1,B=8,H=32;
constexpr double fee=.16*B,D=.32;
constexpr double safe=.309060914933967, danger=.5461206820373906;
using Vec=array<double,K>;
using Path=array<int,T>;
constexpr int L=200;
constexpr int Nfit=48,Nout=16;
inline double binom(int y,double p){
  double q=1;
  for(int i=1;i<=y;i++)q*=double(B-i+1)/i;
  return q*pow(p,y)*pow(1-p,B-y);
}
struct Kernel {
 double a[B+1],b[B+1],lr[B+1],wt[L+1][B+1],x[L+1][B+1];
 int at[L+1][B+1];
 Kernel(){
  for(int y=0;y<=B;y++){
   a[y]=binom(y,safe);b[y]=binom(y,danger);lr[y]=a[y]/b[y];
   for(int j=0;j<=L;j++){
    double p=double(j)/L;
    double w=wt[j][y]=a[y]*p+b[y]*(1-p);
    double v=clamp(L*a[y]*p/w,0.,double(L));
    int h=at[j][y]=min(int(v),L-1);x[j][y]=v-h;
   }
  }
 }
 double post(double p,int y)const{return p*a[y]/(p*a[y]+(1-p)*b[y]);}
} obs;
double summ(const Vec& a){return accumulate(a.begin(),a.end(),0.);}
Vec unif(){Vec v;v.fill(1./K);return v;}
Vec cum(const Vec& v){Vec r;partial_sum(v.begin(),v.end(),r.begin());return r;}
Vec geom(double h){Vec a{};double left=1;for(int i=0;i<T;i++){a[i]=left*h;left-=a[i];}a[T]=left;return a;}
struct Memory{
 Vec v=unif();
 vector<Vec> history;
 // yt=-1 denotes no observation. Divide all hypotheses by the same
 // positive likelihood of 'never recovers', leaving relative likelihoods.
 void learn(const Path &y){
   Vec row{};row[T]=1;bool seen=false;
   for(int t=T-1;t>=0;t--){
    if(y[t]>=0)seen=true;
    row[t]=row[t+1]*(y[t]<0?1.:obs.lr[y[t]]);
   }
   if(!seen)return;
   history.push_back(row);
   for(int iter=0;iter<4;iter++){
    Vec vnew{};vnew.fill(2./K);
    for(auto &r:history){
     Vec z{};for(int h=0;h<K;h++)z[h]=v[h]*r[h];
     double denom=1/summ(z);
     for(int h=0;h<K;h++)vnew[h]+=z[h]*denom;
    }
    for(int h=0;h<K;h++)v[h]=vnew[h]/(history.size()+2.);
   }
   assert(abs(summ(v)-1)<1e-11);
 }
};
struct DP {
 array<array<bool,L+1>,T> ask;
 double val=0;
 // Transition safe posterior through a hazard if still dangerous.
 // Stage cost relative to a state oracle. Measurement is passive and
 // changes only knowledge. Opening and protection give no information.
 void solve(const Vec &haz,double c){
  array<double,L+1> v{},no{};
  for(int t=T-1;t>=0;t--){
   for(int j=0;j<=L;j++){
    double p=double(j)/L;
    double z=clamp(j+(L-j)*haz[t+1],0.,double(L));
    int k=min(L-1,int(z));
    no[j]=min(c*p,(D-c)*(1-p))*H+v[k]+(z-k)*(v[k+1]-v[k]);
   }
   for(int j=0;j<=L;j++){
    double pay=fee;
    for(int y=0;y<=B;y++){
     int k=obs.at[j][y];
     pay+=obs.wt[j][y]*(no[k]+obs.x[j][y]*(no[k+1]-no[k]));
    }
    ask[t][j]=pay<no[j]-1e-12;
    v[j]=min(no[j],pay);
   }
  }
  double z=haz[0]*L;int k=min(L-1,int(z));
  val=v[k]+(z-k)*(v[k+1]-v[k]);
 }
 bool buy(int t,double p)const{return ask[t][clamp(int(p*L+.5),0,L)];}
};
Vec hazards(const Vec& v){
 Vec h{};double left=1;
 for(int i=0;i<T;i++){h[i]=left<1e-12?0.:clamp(v[i]/left,0.,1.);left-=v[i];}
 return h;
}
struct Policy{string name;double a=0,b=0;};
bool trains(const Policy& p){return p.name=="learn"||p.name=="band"||p.name=="period"||p.name=="none";}
struct Agent{
 Memory mem;
 Vec haz{};
 DP dp;
 double p=0,c=0;
 Policy pol;
 Path seen;
 void reset(Policy pi,double price,bool refresh=true){
  pol=pi;c=price;p=0;seen.fill(-1);
  if(refresh){
   haz=hazards(mem.v);
   if(pol.name!="band"&&pol.name!="period"&&pol.name!="none"&&pol.name!="guard")dp.solve(haz,c);
  }
 }
 bool buy(int t){
  p+=(1-p)*haz[t];p=clamp(p,0.,1.);
  if(pol.name=="band")return p>=pol.a&&p<=pol.b;
  if(pol.name=="period")return (t+1)%int(pol.a)==0;
  if(pol.name=="none"||pol.name=="guard")return false;
  return dp.buy(t,p);
 }
 bool act(int t,int y){
  seen[t]=y;
  if(y>=0)p=obs.post(p,y);
  return pol.name!="guard" && D*(1-p)<c-1e-12;
 }
};
double unit(mt19937_64& gen){return double(gen()>>11)*0x1p-53;}
int count8(mt19937_64& gen,double r){
 int x=0;for(int i=0;i<B;i++)x+=unit(gen)<r;return x;
}
ofstream output(string name,string head){
 ofstream f("results/"+name+".csv",ios::binary);assert(f);
 f<<setprecision(15)<<head<<'\n';return f;
}

