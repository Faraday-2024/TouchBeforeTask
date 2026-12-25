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
double unit(mt19937_64& gen){return double(gen()>>11)*0x1p-53;}
int count8(mt19937_64& gen,double r){
 int x=0;for(int i=0;i<B;i++)x+=unit(gen)<r;return x;
}
ofstream output(string name,string head){
 ofstream f("results/"+name+".csv",ios::binary);assert(f);
 f<<setprecision(15)<<head<<'\n';return f;
}

