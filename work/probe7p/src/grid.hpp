#pragma once
#include "clock.hpp"
#include <map>
namespace watch {
constexpr int N=1024;
constexpr double tau=1./512, feeUnit=.01, price=.16;
double q(int y){return .5*(obs.a[y]+obs.b[y]);}
double s(int y){return (obs.a[y]-obs.b[y])/(obs.a[y]+obs.b[y]);}
double factor(int y,int z){return .9*s(y)*s(z);}
const double benefit=[](){double b=0;for(int i=0;i<=B;i++)b+=.072*q(i)*abs(s(i));return b;}();
inline double chance(double g,double d,int y,int z){
 (void)g;return q(z)*(1+d*factor(y,z));
}
struct Belief{
 double g=0,d=0;
 void filter(double u){
  double norm=1+d*u;
  double p=(g+d*u)/norm;
  d=(d+g*u)/norm;g=p;
 }
 void drift(double a=tau,double b=tau){
  g=a+(1.-a-b)*g;d*=1.-b;
 }
 void advance(double u,double a=tau,double b=tau){
  if(u!=0)filter(u);
  drift(a,b);
 }
};
inline int node(int row,int col){return (row*(row+1))/2+col;}
struct Tri{
 int i,j,k;
 double a,b;
 double mix(const double *x)const{return x[i]+a*(x[j]-x[i])+b*(x[k]-x[i]);}
 template<typename V>double at(const V& x,int y)const{return x[i][y]+a*(x[j][y]-x[i][y])+b*(x[k][y]-x[i][y]);}
};
Tri tri(Belief p,int n){
 // Interpolate the lower triangle (row >= col) in (g,abs(d)).
 double g=clamp(p.g,0.,1.)*n,d=clamp(abs(p.d)*n,0.,g);
 int i=min(n-1,int(g)),j=min(i,int(d));
 double a=g-i,b=d-j;
 if(a>=b||i==j)return {node(i,j),node(i+1,j),node(i+1,j+1),max(0.,a-b),b};
 return {node(i,j),node(i,j+1),node(i+1,j+1),b-a,a};
}
struct Policy{
 int n;
 vector<double> early;
 vector<array<double,B+1>> late;
 explicit Policy(int m=96):n(m),early(node(m+1,0)),late(node(m+1,0)){}
 bool read(Belief p)const{return tri(p,n).mix(early.data())>1.e-12;}
 bool check(Belief p,int y)const{return tri(p,n).at(late,y)>1.e-12;}
 double margin(Belief p)const{return tri(p,n).mix(early.data());}
};
struct Point{Tri w;double prob;};
struct Surface{
 int n;double alpha,beta,cy,cz;
 vector<Belief> x;
 vector<double> v;
 vector<Tri> wait;
 vector<array<array<Point,B+1>,B+1>> after;
 Policy solution;
 int steps=0;
 Surface(int m,double a=tau,double b=tau,double first=feeUnit,double second=feeUnit):
  n(m),alpha(a),beta(b),cy(first),cz(second),x(node(n+1,0)),v(x.size()),wait(x.size()),after(x.size()),solution(n){
  for(int i=0;i<=n;i++)for(int j=0;j<=i;j++){
   int k=node(i,j);
   auto p=x[k]=Belief{double(i)/n,double(j)/n};
   p.drift(a,b);wait[k]=tri(p,n);
   for(int y=0;y<=B;y++){
    double sum=0;
    for(int z=0;z<=B;z++){
     Belief u=x[k];double prob=chance(u.g,u.d,y,z);
     sum+=prob;u.advance(factor(y,z),a,b);
     after[k][y][z]={tri(u,n),prob};
    }
    assert(abs(sum-1.)<1.e-12);
   }
  }
 }
 void advance(){
  vector<double> next(v.size());
  for(int i=0;i<int(v.size());i++){
   double free=wait[i].mix(v.data()),option=0.;
   for(int y=0;y<=B;y++){
    double pay=cz;
    for(auto& p:after[i][y])pay+=p.prob*p.w.mix(v.data());
    double value=free-pay;
    solution.late[i][y]=value;option+=q(y)*max(0.,value);
   }
   double saving=benefit*x[i].d+option-cy;
   solution.early[i]=saving;
   // Store optimal improvement against never buying, as a negative cost.
   next[i]=free-max(0.,saving);
  }
  steps++;v.swap(next);
 }
 void until(int horizon){while(steps<horizon)advance();}
};
Policy solve(int n=96,int h=96,double first=feeUnit,double second=feeUnit,double a=tau,double b=tau){
 Surface dp(n,a,b,first,second);dp.until(h);return dp.solution;
}
}

