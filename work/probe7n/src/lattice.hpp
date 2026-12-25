#pragma once
#include "clock.hpp"
// Posterior over monotone recovery curves. Integral number of probability
// units M allocated over 13 cells; sum over all paths by dynamic programming.
constexpr int M=24;
using Levels=array<double,M+1>;
using Matrix=array<Vec,K>;
struct Moments{
 Vec f{};Matrix joint{};
};
struct Choice{
 int ix=-1;
 Vec now{},later{},variance{};
 double value=0;
};
inline double cost(double p,double c){return min(c*p,(D-c)*(1-p));}
// These risk expressions accept unnormalised probability masses, allowing
// summation over y with the appropriate predictive probability.
inline double risk(double mass,double tot,double c){return min(c*mass,(D-c)*(tot-mass));}
Choice pick(const Moments &m,double c,int future,bool optional,bool mse=false){
 Choice o;
 double best=-1.e50;
 for(int t=0;t<T;t++){
  double p=m.f[t];
  for(int j=0;j<T;j++){
   const double pj=m.f[j];
   const double base=cost(pj,c);
   if(j>=t)o.now[t]+=base;
   if(future)o.later[t]+=base;
   for(int y=0;y<=B;y++){
    const double b=obs.b[y],delta=obs.a[y]-b,py=b+delta*p;
    // For j>=t the same episode has P(zj & zt)=P(zt).
    if(j>=t)o.now[t]-=risk(b*pj+delta*p,py,c);
    if(future||mse){
     // Across independent episodes P(zj' & zt) = E[Fj Ft].
     const double mass=b*pj+delta*m.joint[t][j];
     if(future)o.later[t]-=risk(mass,py,c);
     const double diff=mass-py*pj;
     o.variance[t]+=diff*diff/py;
    }
   }
  }
  double value=mse?o.variance[t]:o.now[t]+future*o.later[t];
  if(value>best+1e-12){best=value;o.ix=t;}
 }
 o.value=best;
 if(optional&&best<=fee/H+1e-12)o.ix=-1;
 return o;
}
struct Lattice{
 array<Levels,T> likelihood;
 Levels weight;
 Lattice(){
  for(auto& r:likelihood)r.fill(1.);
  weight[0]=1.;
  for(int i=1;i<=M;i++)weight[i]=weight[i-1]*(i-1+2./K)/i;
 }
 void record(int t,int y){
  if(t<0)return;
  auto &r=likelihood[t];double mx=0.;
  for(int k=0;k<=M;k++){
   double p=double(k)/M;
   r[k]*=p*obs.a[y]+(1-p)*obs.b[y];mx=max(mx,r[k]);
  }
  assert(mx>0);
  for(double& z:r)z/=mx;
 }
 Moments calc(bool both)const{
  array<Levels,T> back{};
  for(int j=0;j<=M;j++)back[T-1][j]=weight[M-j];
  for(int t=T-2;t>=0;t--){
   for(int j=0;j<=M;j++)for(int l=j;l<=M;l++)
    back[t][j]+=weight[l-j]*likelihood[t+1][l]*back[t+1][l];
  }
  Moments m;
  Levels fwd{};fwd[0]=1.;
  array<Vec,M+1> prefix{};
  for(int t=0;t<T;t++){
   Levels next{};array<Vec,M+1> npr{};
   double den=0;
   for(int j=0;j<=M;j++){
    for(int i=0;i<=j;i++){
     double v=weight[j-i]*likelihood[t][j];
     next[j]+=v*fwd[i];
     if(both)for(int b=0;b<t;b++)npr[j][b]+=v*prefix[i][b];
    }
    double p=double(j)/M;npr[j][t]=next[j]*p;
    den+=next[j]*back[t][j];
    m.f[t]+=npr[j][t]*back[t][j];
    if(both)for(int b=0;b<=t;b++)m.joint[b][t]+=p*npr[j][b]*back[t][j];
   }
   assert(den>0);
   m.f[t]/=den;
   if(both){
    for(int b=0;b<=t;b++){m.joint[b][t]/=den;m.joint[t][b]=m.joint[b][t];}
    prefix=npr;
   }
   fwd=next;
  }
  return m;
 }
};

