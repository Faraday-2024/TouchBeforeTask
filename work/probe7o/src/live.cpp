#include "live.hpp"
#include <map>
int main(){
 auto val=output("live_val","name,index,parameter,total");
 auto all=output("live","rep,world,policy,loss,fee,check,late,early,speed,finalSpeed,nll,error,alarm,high,clarity,truth,first,after");
 auto trace=output("live_trace","event,h,b,y,check,z,state,act");
 auto table=output("live_grid","idx,h,at,p,y,buy,value");
 for(auto h:hs)policy.emplace_back(h);
 for(int k:{0,2,5,8,13,18,24}){
  auto &s=policy[k];for(int j=0;j<=s.size;j+=4)for(int y=0;y<=B;y++)
   table<<k<<','<<hs[k]<<','<<j<<','<<double(j)/s.size<<','<<y<<','<<s.buy[j][y]<<','<<s.value[j]<<'\n';
 }
 vector<Plan> choices,chosen={{"adapt",'a'},{"always",'y'},{"never",'n'}};
 for(int k=0;k<int(hs.size());k++){choices.push_back({"single",'s',k});choices.push_back({"schedule",'p',k});}
 for(auto d:gaps){choices.push_back({"period",'g',d});choices.push_back({"random",'r',d});}
 for(int y=0;y<=B;y++)choices.push_back({"clear",'c',y});
 vector<double> total(choices.size());
 for(int i=0;i<96;i++)for(int w=0;w<4;w++){
  Tape tape(1760101,i,w);
  for(int j=0;j<int(choices.size());j++)total[j]+=simulate(tape,choices[j]).loss/(96*4*E);
 }
 map<string,int> best;
 for(int j=0;j<int(choices.size());j++){
  auto p=choices[j];double value=(p.style=='s'||p.style=='p')?hs[p.param]:(p.style=='c'?abs(signal(p.param)):double(p.param));
  val<<p.name<<','<<p.param<<','<<value<<','<<total[j]<<'\n';
  if(!best.count(p.name)||total[best[p.name]]>total[j])best[p.name]=j;
 }
 for(auto &it:best){
  auto q=choices[it.second];chosen.push_back(q);
  cout<<it.first<<" "<<q.param<<" "<<total[it.second]<<endl;
 }
 for(int w=0;w<8;w++){
  for(int i=0;i<512;i+=2){
   Tape a(1766101,i,w),b(1766101,i+1,w);
   Calendar x{},y{};double original=0,swapCount=0;
   auto emit=[&](int rep,string name,Metrics s){
    all<<rep<<','<<cases[w]<<','<<name;s.row(all);
    if(name=="adapt")original+=s.probe;
    if(name=="swap")swapCount+=s.probe;
   };
   for(auto p:chosen){
    emit(i,p.name,simulate(a,p,p.style=='a'?&x:nullptr,nullptr,i==0&&w==4&&p.style=='a'?&trace:nullptr));
    emit(i+1,p.name,simulate(b,p,p.style=='a'?&y:nullptr));
   }
   emit(i,"swap",simulate(a,Plan{"swap",'x'},nullptr,&y));
   emit(i+1,"swap",simulate(b,Plan{"swap",'x'},nullptr,&x));
   assert(original==swapCount);
  }
  cout<<cases[w]<<" done"<<endl;
 }
 return 0;
}
