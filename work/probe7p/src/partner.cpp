#include "partner.hpp"
#include <sstream>
using namespace slots;
int main(){
 cout<<setprecision(12)<<"balanced covariance "<<finder.cov<<" contrast "<<.9*finder.cov*finder.cov<<endl;
 auto offers=output("offers","channels,dead,horizon,n,gain,fullPair");
 for(int count:{1,2,4})for(double prior:{0.,.25,.5,.75,1.})for(int horizon:{64,128,256,512,1024,2048,4096}){
  Memory m(prior);m.pending=0.;
  for(int j=0;j<count;j++)m.a[j]=m.b[j]=(1.-prior)/(2*count);
  for(int n=1;n<=64;n*=2)offers<<count<<','<<prior<<','<<horizon<<','<<n<<','<<finder.offer(m,0,n,horizon)<<','<<finder.offer(m,0,1,horizon,true)<<'\n';
 }
 auto validation=output("partner_validation","policy,start,n,stop,loss");
 auto data=output("partner",labels);
 auto trace=output("partner_trace","world,block,truth,sign,dead,pending,top,slot,n,gain,endDead,endTop,cost");
 vector<Station> val;val.reserve(128);
 for(int w:{0,1})for(int i=0;i<64;i++)val.emplace_back(1830101,i,w);
 vector<Method> plans={{"batch",'v'},{"blind",'n'},{"onlyOne",'p'},{"short",'s'},{"noDead",'h'}};
 double overall=1.;string top;
 for(Method option:vector<Method>{{"rotate",'r'},{"rank",'g'},{"spread",'a'}}){
  Method best;double score=1;
  for(int start:{0,3,6,9,12})for(int n:{4,8,16,32,64})for(double stop:{.4,.65,.9,.98}){
   option.start=start;option.length=n;option.stop=stop;
   double v=0;
   for(int i=0;i<128;i++)v+=run(val[i],option).loss/(steps*64)*(i<64?.25:.75);
   validation<<option.name<<','<<start+1<<','<<n<<','<<stop<<','<<v<<'\n';
   if(v<score){best=option;score=v;}
  }
  if(score<overall){overall=score;top=best.name;}
  plans.push_back(best);cout<<best.name<<" start "<<best.start+1<<" length "<<best.length<<" stop "<<best.stop<<" loss "<<score<<endl;
 }
 cout<<"best "<<top<<endl;
 for(int w=0;w<int(modes.size());w++){
  for(int i=0;i<384;i++){
   Station t(1836101,i,w);
   for(auto &p:plans){
    bool show=i==0&&p.type=='v';
    if(show){
     // Each block is tagged by adding the world to its line below.
     ostringstream track;track<<setprecision(15);
     auto l=run(t,p,&track);
     data<<i<<','<<modes[w]<<','<<p.name;l.write(data);
     istringstream source(track.str());string line;
     while(getline(source,line))trace<<modes[w]<<','<<line<<'\n';
    }else{
     auto l=run(t,p);data<<i<<','<<modes[w]<<','<<p.name;l.write(data);
    }
   }
  }
  cout<<modes[w]<<" complete"<<endl;
 }
}
